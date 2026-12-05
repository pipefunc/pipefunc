"""Comprehensive tests for first-class ragged/irregular array support (`j*` + `RaggedArray`)."""

from __future__ import annotations

import builtins
import importlib.util
import json
import sys
import types
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from pipefunc import Pipeline, RaggedArray, pipefunc
from pipefunc._run_status import status_from_run_folder
from pipefunc.exceptions import ErrorSnapshot, PropagatedErrorSnapshot
from pipefunc.map import (
    MapSpec,
    RunInfo,
    load_all_outputs,
    load_dataframe,
    load_outputs,
    load_xarray_dataset,
    run_map,
    run_map_async,
)
from pipefunc.map import (
    RaggedArray as MapRaggedArray,
)
from pipefunc.map._ragged import RaggedLayout, validate_ragged_row
from pipefunc.map._ragged_io import (
    ragged_staging_dir,
    read_ragged_storage_flat,
    read_unresolved_ragged_slice,
    stage_producer_parent,
)
from pipefunc.map._storage_array._dict import DictArray
from pipefunc.map.xarray import load_xarray, xarray_dataset_from_results

if TYPE_CHECKING:
    from pathlib import Path

has_zarr = importlib.util.find_spec("zarr") is not None
has_polars = importlib.util.find_spec("polars") is not None
has_adaptive = importlib.util.find_spec("adaptive") is not None


# ---------------------------------------------------------------------------
# Module-level picklable functions (for ProcessPoolExecutor tests)
# ---------------------------------------------------------------------------


@pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
def _split_doc(doc: str) -> list[str]:
    return doc.split()


@pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
def _embed_chunk(chunks: str) -> int:
    return len(chunks)


@pipefunc(output_name="summary", mapspec="emb[i, :] -> summary[i]")
def _sum_emb(emb: np.ndarray) -> int:
    return int(np.sum(emb))


@pipefunc(
    output_name="out",
    mapspec="chunks[i, j*], k[k] -> out[i, j*, k, p]",
    internal_shape="?",
)
def _r2_fail_at_k0_dynamic(chunks: int, k: int) -> np.ndarray:
    if k == 0:
        msg = f"fail at k=0 for {chunks}"
        raise ValueError(msg)
    return np.array([chunks, chunks + 1])


@pipefunc(output_name="summary", mapspec="out[i, :, k, :] -> summary[i, k]")
def _r2_sum_dynamic_out(out: np.ndarray) -> int:
    return int(np.sum(out))


@pipefunc(
    output_name=("chunks", "count"),
    mapspec="x[i] -> chunks[i, j*], count[i]",
)
def _r3_mixed_producer_with_drift(x: int, mode_file: str) -> tuple[list[int], int]:
    from pathlib import Path

    mode = Path(mode_file).read_text(encoding="utf-8").strip()
    if mode == "drift":
        return [x * 100] * (x + 2), 900 + x
    return [x * 10 + j for j in range(x)], 100 * x + x


def _make_basic_pipeline() -> Pipeline:
    return Pipeline([_split_doc, _embed_chunk, _sum_emb])


# ===========================================================================
# 1. Public Exports & RaggedArray / RaggedLayout Core API
# ===========================================================================


def test_public_exports() -> None:
    assert RaggedArray is MapRaggedArray


def test_ragged_array_api_indexing_and_methods() -> None:
    ra = RaggedArray.from_lists([[10, 20], [], [30, 40, 50]])
    assert ra.shape == (3, None)
    assert ra.ndim == 2
    assert len(ra) == 3
    assert ra.total == 5
    assert ra.parent_shape == (3,)
    assert ra.parent_axes == ("i",)
    assert ra.ragged_axis == "j"
    assert ra.lengths.tolist() == [2, 0, 3]
    assert ra.offsets.tolist() == [0, 2, 2, 5]
    assert ra.error_parents == ()
    assert not ra.contains_error
    assert "RaggedArray(" in repr(ra)

    # Single-parent and tuple indexing (including negative indices)
    assert ra[0].tolist() == [10, 20]
    assert ra[1].tolist() == []
    assert ra[-1].tolist() == [30, 40, 50]
    assert ra[0, 1] == 20
    assert ra[-1, -1] == 50
    assert ra[2, 1:].tolist() == [40, 50]

    # Iteration and to_list
    assert [row.tolist() for row in ra] == [[10, 20], [], [30, 40, 50]]
    assert ra.to_list() == [[10, 20], [], [30, 40, 50]]

    # Parent slice -> sub-RaggedArray
    sub = ra[1:]
    assert isinstance(sub, RaggedArray)
    assert sub.shape == (2, None)
    assert sub.to_list() == [[], [30, 40, 50]]

    # Ragged axis slice while slicing parents
    first_items = ra[:, :1]
    assert isinstance(first_items, RaggedArray)
    assert first_items.to_list() == [[10], [], [30]]

    # astype & equality
    ra_int = ra.astype(np.int64)
    assert ra_int.dtype == np.int64
    assert ra_int == ra
    assert ra != RaggedArray.from_lists([[10, 99], [], [30, 40, 50]])
    assert ra != [[10, 20], [], [30, 40, 50]]

    # Index error & type error cases
    with pytest.raises(IndexError, match="out of bounds"):
        _ = ra[5]
    with pytest.raises(IndexError, match="out of bounds"):
        _ = ra[0, 5]
    with pytest.raises(IndexError, match="Too many indices"):
        _ = ra[0, 0, 0]
    with pytest.raises(IndexError, match="integer while slicing parent"):
        _ = ra[:, 0]
    with pytest.raises(TypeError, match="Unsupported RaggedArray index type"):
        _ = ra["bad"]  # type: ignore[index]

    # RaggedLayout serialization round-trip & validation
    layout = RaggedLayout.from_lengths(("i",), (3,), "j", np.array([2, 0, 3]))
    assert RaggedLayout.from_metadata(layout.to_metadata(), layout.offsets) == layout
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        RaggedLayout(
            parent_shape=(2,),
            offsets=np.array([0, 3, 2], dtype=np.int64),
            parent_axes=("i",),
            ragged_axis="j",
        )


def test_ragged_array_to_awkward_import_error_and_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    ra = RaggedArray.from_lists([[1, 2], [], [3]]).astype(np.int64)

    # 1. Missing awkward raises ImportError
    real_import = builtins.__import__

    def fake_import_missing(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "awkward":
            msg = "No module named 'awkward'"
            raise ImportError(msg)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import_missing)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, orig=importlib.util.find_spec: None if name == "awkward" else orig(name),
    )
    with pytest.raises(ImportError, match="awkward"):
        ra.to_awkward()

    # 2. Mock awkward module verifies fast ListOffsetArray path & fallback path
    fake_ak = types.ModuleType("awkward")

    class _FakeArray:
        def __init__(self, payload: Any) -> None:
            self.payload = payload
            self.layout = ("layout", payload)

    class _FakeIndex64:
        def __init__(self, offsets: np.ndarray) -> None:
            self.offsets = offsets

    class _FakeListOffsetArray:
        def __init__(self, offsets: _FakeIndex64, content: Any) -> None:
            self.offsets = offsets
            self.content = content

    fake_contents = types.SimpleNamespace(ListOffsetArray=_FakeListOffsetArray)
    fake_index = types.SimpleNamespace(Index64=_FakeIndex64)
    fake_ak.Array = _FakeArray  # type: ignore[attr-defined]
    fake_ak.from_numpy = _FakeArray  # type: ignore[attr-defined]
    fake_ak.contents = fake_contents  # type: ignore[attr-defined]
    fake_ak.index = fake_index  # type: ignore[attr-defined]

    monkeypatch.setattr(builtins, "__import__", real_import)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, orig=importlib.util.find_spec: object() if name == "awkward" else orig(name),
    )
    monkeypatch.setitem(sys.modules, "awkward", fake_ak)

    ak_fast = ra.to_awkward()
    assert isinstance(ak_fast.payload, _FakeListOffsetArray)
    np.testing.assert_array_equal(ak_fast.payload.offsets.offsets, [0, 2, 2, 3])

    # Multi-parent takes fallback to_list() path
    ra_2d = RaggedArray.from_nested([[[1], [2, 3]]], parent_axes=("a", "b"), ragged_axis="j")
    ak_fallback = ra_2d.to_awkward()
    assert ak_fallback.payload == [[[1], [2, 3]]]


def test_result_dict_type_cast_ragged() -> None:
    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split_ints(doc: str) -> list[int]:
        return [len(w) for w in doc.split()]

    @pipefunc(output_name="scaled", mapspec="chunks[i, j*] -> scaled[i, j*]")
    def scale(chunks: int) -> float:
        return chunks * 0.5

    pipeline = Pipeline([split_ints, scale])
    results = pipeline.map({"doc": ["hi there", "", "a"]}, parallel=False, storage="dict")
    assert results["chunks"].output.dtype == object
    assert results["scaled"].output.dtype == object

    casted_copy = results.type_cast(inplace=False)
    assert results["chunks"].output.dtype == object  # original untouched
    assert casted_copy["chunks"].output.dtype == np.int64
    assert casted_copy["scaled"].output.dtype == np.float64
    assert casted_copy["chunks"].output.to_list() == [[2, 5], [], [1]]
    assert casted_copy["scaled"].output.to_list() == [[1.0, 2.5], [], [0.5]]

    results.type_cast(inplace=True)
    assert results["chunks"].output.dtype == np.int64
    assert results["scaled"].output.dtype == np.float64


# ===========================================================================
# 2. MapSpec Parsing, Round-Trip, Properties & Explicit Rejections
# ===========================================================================


def test_mapspec_ragged_parsing_and_properties() -> None:
    prod = MapSpec.from_string("doc[i] -> chunks[i, j*]")
    assert str(prod) == "doc[i] -> chunks[i, j*]"
    assert prod.has_ragged
    assert prod.is_ragged_producer
    assert not prod.is_ragged_consumer
    assert prod.ragged_axis == "j"
    assert prod.ragged_output_names == ("chunks",)
    assert prod.regular_output_names == ()

    cons = MapSpec.from_string("chunks[i, j*], prompt[k] -> resp[i, j*, k]")
    assert str(cons) == "chunks[i, j*], prompt[k] -> resp[i, j*, k]"
    assert cons.has_ragged
    assert not cons.is_ragged_producer
    assert cons.is_ragged_consumer
    assert cons.ragged_axis == "j"

    mixed = MapSpec.from_string("doc[i] -> chunks[i, j*], count[i]")
    assert str(mixed) == "doc[i] -> chunks[i, j*], count[i]"
    assert mixed.is_ragged_producer
    assert mixed.ragged_output_names == ("chunks",)
    assert mixed.regular_output_names == ("count",)

    # Rename & rename_axes preserve ragged marker
    assert str(prod.rename({"doc": "text", "chunks": "toks"})) == "text[i] -> toks[i, j*]"
    assert str(prod.rename_axes({"i": "d", "j": "t"})) == "doc[d] -> chunks[d, t*]"
    assert str(prod.add_axes("k")) == "doc[i, k] -> chunks[i, k, j*]"


@pytest.mark.parametrize(
    ("expr", "match"),
    [
        ("x[i] -> y[i, j*, k*]", "Only one ragged axis per array"),
        ("a[i, j*] -> b[i, k*]", "At most one distinct ragged axis"),
        ("doc[i] -> a[i, j*], b[i, k*]", "At most one distinct ragged axis"),
        ("... -> x[j*]", "at least one regular parent axis"),
        ("x[j*] -> y[j*]", "at least one regular parent axis"),
        ("a[i] -> x[i, j*, k]", "extra internal axis"),
        ("chunks[i, j*] -> emb[i, j]", "must also be marked ragged"),
        ("y[:, j*] -> z[j*]", "at least one regular parent axis"),
        ("x[k], y[:, j*] -> z[k, j*]", "Column slicing across ragged axis"),
        ("y[:, j*, k] -> z[j*, k]", "Column slicing across ragged axis"),
        ("x[i] -> rev[j*, i]", "cannot appear after ragged axis"),
        ("x[a, b] -> multi[a, j*, b]", "cannot appear after ragged axis"),
        ("x[j*, i] -> out[j*, i]", "Parent axis\\(es\\) must precede ragged axis"),
    ],
)
def test_mapspec_v1_rejections(expr: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        MapSpec.from_string(expr)


def test_pipeline_v1_rejections(tmp_path: Path) -> None:
    # 1. Missing `*` on ragged axis element-wise indexing in downstream consumer
    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        return doc.split()

    @pipefunc(output_name="emb", mapspec="chunks[i, j] -> emb[i, j]")
    def bad_consumer(chunks: str) -> int:
        return len(chunks)

    with pytest.raises(ValueError, match="is ragged along axis 'j'"):
        Pipeline([split, bad_consumer])

    # 2. Column slice across ragged axis on multi-parent
    @pipefunc(output_name="y", mapspec="x[a, b] -> y[a, b, j*]")
    def prod_2d(x: int) -> list[int]:
        return [x]

    @pipefunc(output_name="z", mapspec="y[:, b, j*] -> z[b, j*]")
    def col_slice(y: Any) -> int:
        return 1

    with pytest.raises(ValueError, match="Column slicing across ragged axis"):
        Pipeline([prod_2d, col_slice])

    # 2b. Column slice across ragged parent axis on root ragged input
    @pipefunc(output_name="z", mapspec="y[:, b, j*] -> z[b, j*]")
    def root_col_slice(y: Any) -> int:
        return 1

    p_root_col = Pipeline([root_col_slice])
    with pytest.raises(ValueError, match="Column slicing across ragged axis"):
        p_root_col.map({"y": [[[1], [2]], [[3], [4]]]}, parallel=False)
    ra_parent_slice = RaggedArray.from_nested(
        [[[1], [2]], [[3], [4]]],
        parent_axes=("a", "b"),
        ragged_axis="j",
    )
    with pytest.raises(ValueError, match="Column slicing across ragged axis"):
        p_root_col.map({"y": ra_parent_slice}, parallel=False)

    # 3. `internal_shape` on ragged producer (both on @pipefunc and via map internal_shapes)
    with pytest.raises(ValueError, match="internal_shape"):

        @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]", internal_shape=(2,))
        def bad_internal(doc: str) -> list[str]:
            return doc.split()

    p_internal = Pipeline([split])
    with pytest.raises(ValueError, match="internal_shape"):
        p_internal.map(
            {"doc": ["a b"]},
            internal_shapes={"chunks": (2,)},
            parallel=False,
            storage="dict",
        )

    # 4. `fixed_indices` on ragged axis
    p_basic = _make_basic_pipeline()
    with pytest.raises(ValueError, match="Cannot fix ragged axis"):
        p_basic.map({"doc": ["a b"]}, fixed_indices={"j": 0}, parallel=False, storage="dict")

    # 5. adaptive.create_learners rejection
    if has_adaptive:
        from pipefunc.map.adaptive import create_learners

        with pytest.raises(NotImplementedError, match="Ragged"):
            create_learners(p_basic, {"doc": ["a b"]}, run_folder=tmp_path / "adaptive")


@pytest.mark.parametrize(
    "bad_row",
    [
        "bare string",
        b"bare bytes",
        bytearray(b"abc"),
        {"k": "v"},
        {1, 2, 3},
        42,
        np.array(5),
    ],
)
def test_disallowed_ragged_row_types(bad_row: Any) -> None:
    with pytest.raises(TypeError):
        validate_ragged_row(bad_row, "chunks", "split")

    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def bad_producer(doc: int) -> Any:
        return bad_row

    pipeline = Pipeline([bad_producer])
    with pytest.raises(TypeError):
        pipeline.map({"doc": [1]}, parallel=False, storage="dict")


# ===========================================================================
# 3. Core Execution Patterns (Producer -> Consumer -> Reducer, Joins, Broadcast, etc.)
# ===========================================================================


def test_basic_producer_consumer_reducer() -> None:
    pipeline = _make_basic_pipeline()
    results = pipeline.map(
        {"doc": ["hello world", "a b c", "single"]},
        parallel=False,
        storage="dict",
    )
    chunks = results["chunks"].output
    emb = results["emb"].output
    summary = results["summary"].output
    assert isinstance(chunks, RaggedArray)
    assert isinstance(emb, RaggedArray)
    assert chunks.to_list() == [["hello", "world"], ["a", "b", "c"], ["single"]]
    assert emb.to_list() == [[5, 5], [1, 1, 1], [6]]
    assert summary.tolist() == [10, 3, 6]


def test_multi_parent_consumer_reducer_and_partial_slice() -> None:
    @pipefunc(output_name="y", mapspec="x[a, b] -> y[a, b, j*]")
    def produce(x: int) -> list[int]:
        return list(range(x))

    @pipefunc(output_name="z", mapspec="y[a, b, j*] -> z[a, b, j*]")
    def consume(y: int) -> int:
        return y * 10

    @pipefunc(output_name="s", mapspec="z[a, b, :] -> s[a, b]")
    def reduce_row(z: np.ndarray) -> int:
        return int(np.sum(z))

    @pipefunc(output_name="sub", mapspec="z[a, :, :] -> sub[a]")
    def partial_slice(z: RaggedArray) -> list[list[int]]:
        assert isinstance(z, RaggedArray)
        assert z.parent_axes == ("b",)
        return z.to_list()

    pipeline = Pipeline([produce, consume, reduce_row, partial_slice])
    x = np.array([[2, 0, 1], [3, 1, 0]])
    results = pipeline.map({"x": x}, parallel=False, storage="dict")

    assert isinstance(results["y"].output, RaggedArray)
    assert results["y"].output.shape == (2, 3, None)
    assert results["z"].output.to_list() == [
        [[0, 10], [], [0]],
        [[0, 10, 20], [0], []],
    ]
    assert results["s"].output.tolist() == [[10, 0, 0], [30, 0, 0]]
    assert results["sub"].output.tolist() == [
        [[0, 10], [], [0]],
        [[0, 10, 20], [0], []],
    ]


def test_non_mapspec_downstream_and_type_validation() -> None:
    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        return doc.split()

    @pipefunc(output_name="stats")
    def aggregate(chunks: RaggedArray) -> tuple[int, list[int]]:
        assert isinstance(chunks, RaggedArray)
        return chunks.total, chunks.lengths.tolist()

    pipeline = Pipeline([split, aggregate], validate_type_annotations=True)
    results = pipeline.map({"doc": ["a b", "", "c d e"]}, parallel=False, storage="dict")
    assert results["stats"].output == (5, [2, 0, 3])

    # Incompatible annotation raises TypeError during pipeline validation
    @pipefunc(output_name="bad_stats")
    def bad_agg(chunks: int) -> int:
        return chunks

    with pytest.raises(TypeError, match="Inconsistent type annotations"):
        Pipeline([split, bad_agg], validate_type_annotations=True)


def test_parent_axis_join() -> None:
    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        return doc.split()

    @pipefunc(output_name="score", mapspec="chunks[i, j*], weight[i] -> score[i, j*]")
    def score(chunks: str, weight: int) -> int:
        return len(chunks) * weight

    pipeline = Pipeline([split, score])
    results = pipeline.map(
        {"doc": ["hi world", "", "abc"], "weight": [2, 100, 3]},
        parallel=False,
        storage="dict",
    )
    assert results["score"].output.to_list() == [[4, 10], [], [9]]


def test_extra_regular_broadcast_axes_both_orders_and_reducer() -> None:
    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        return doc.split()

    @pipefunc(output_name="resp_tail", mapspec="chunks[i, j*], prompt[k] -> resp_tail[i, j*, k]")
    def apply_tail(chunks: str, prompt: str) -> str:
        return f"{prompt}:{chunks}"

    @pipefunc(output_name="resp_head", mapspec="prompt[k], chunks[i, j*] -> resp_head[k, i, j*]")
    def apply_head(prompt: str, chunks: str) -> str:
        return f"{prompt}:{chunks}"

    @pipefunc(output_name="summary", mapspec="resp_tail[i, :, k] -> summary[i, k]")
    def join_row(resp_tail: np.ndarray) -> str:
        return "|".join(resp_tail.tolist())

    pipeline = Pipeline([split, apply_tail, apply_head, summary := join_row])
    del summary
    results = pipeline.map(
        {"doc": ["a b", "", "c"], "prompt": ["P0", "P1"]},
        parallel=False,
        storage="dict",
    )
    rt = results["resp_tail"].output
    rh = results["resp_head"].output
    assert rt.shape == (3, None, 2)
    assert rh.shape == (2, 3, None)
    assert rt[0, :, 0].tolist() == ["P0:a", "P0:b"]
    assert rt[0, :, 1].tolist() == ["P1:a", "P1:b"]
    assert rt[1, :, 0].tolist() == []
    assert rh[0, 0, :].tolist() == ["P0:a", "P0:b"]
    assert rh[1, 2, :].tolist() == ["P1:c"]
    assert results["summary"].output.tolist() == [
        ["P0:a|P0:b", "P1:a|P1:b"],
        ["", ""],
        ["P0:c", "P1:c"],
    ]


@pytest.mark.parametrize("internal_shape", [(3,), ("?",)])
def test_consumer_regular_internal_shape(internal_shape: tuple[int | str, ...]) -> None:
    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        return doc.split()

    @pipefunc(
        output_name="vec",
        mapspec="chunks[i, j*] -> vec[i, j*, d]",
        internal_shape=internal_shape,  # type: ignore[arg-type]
    )
    def embed_vec(chunks: str) -> np.ndarray:
        n = len(chunks)
        return np.array([n, n + 1, n + 2])

    pipeline = Pipeline([split, embed_vec])
    results = pipeline.map({"doc": ["hi there", "", "x"]}, parallel=False, storage="dict")
    vec = results["vec"].output
    assert isinstance(vec, RaggedArray)
    assert vec.shape == (3, None, 3)
    assert vec[0].tolist() == [[2, 3, 4], [5, 6, 7]]
    assert vec[1].shape == (0, 3)
    assert vec[2].tolist() == [[1, 2, 3]]


def test_multi_output_ragged_producers() -> None:
    # 1. Matching ragged outputs
    @pipefunc(output_name=("chunks", "scores"), mapspec="doc[i] -> chunks[i, j*], scores[i, j*]")
    def split_and_score(doc: str) -> tuple[list[str], list[int]]:
        words = doc.split()
        return words, [len(w) for w in words]

    @pipefunc(output_name="weighted", mapspec="chunks[i, j*], scores[i, j*] -> weighted[i, j*]")
    def combine(chunks: str, scores: int) -> str:
        return f"{chunks}({scores})"

    p1 = Pipeline([split_and_score, combine])
    r1 = p1.map({"doc": ["ab c", "", "def"]}, parallel=False, storage="dict")
    assert r1["chunks"].output.to_list() == [["ab", "c"], [], ["def"]]
    assert r1["scores"].output.to_list() == [[2, 1], [], [3]]
    assert r1["weighted"].output.to_list() == [["ab(2)", "c(1)"], [], ["def(3)"]]

    # 2. Mismatched lengths raise ValueError
    @pipefunc(output_name=("a", "b"), mapspec="doc[i] -> a[i, j*], b[i, j*]")
    def mismatched(doc: str) -> tuple[list[str], list[int]]:
        return doc.split(), [1]

    p2 = Pipeline([mismatched])
    with pytest.raises(ValueError, match="length"):
        p2.map({"doc": ["one two"]}, parallel=False, storage="dict")

    # 3. Mixed ragged + regular outputs
    @pipefunc(output_name=("chunks", "count"), mapspec="doc[i] -> chunks[i, j*], count[i]")
    def split_and_count(doc: str) -> tuple[list[str], int]:
        words = doc.split()
        return words, len(words)

    p3 = Pipeline([split_and_count])
    r3 = p3.map({"doc": ["a b", "", "c d e"]}, parallel=False, storage="dict")
    assert r3["chunks"].output.to_list() == [["a", "b"], [], ["c", "d", "e"]]
    assert r3["count"].output.tolist() == [2, 0, 3]


def test_root_ragged_inputs_and_defaults() -> None:
    @pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
    def double(chunks: int) -> int:
        return chunks * 2

    @pipefunc(output_name="summary", mapspec="emb[i, :] -> summary[i]")
    def total(emb: np.ndarray) -> int:
        return int(np.sum(emb))

    pipeline = Pipeline([double, total])
    nested = [[1, 2], [], [3, 4, 5]]

    # Nested Python list-of-lists
    r_list = pipeline.map({"chunks": nested}, parallel=False, storage="dict")
    assert r_list["emb"].output.to_list() == [[2, 4], [], [6, 8, 10]]
    assert r_list["summary"].output.tolist() == [6, 0, 24]

    # RaggedArray directly
    ra = RaggedArray.from_lists(nested)
    r_ra = pipeline.map({"chunks": ra}, parallel=False, storage="dict")
    assert r_ra["emb"].output == r_list["emb"].output
    assert r_ra["summary"].output.tolist() == [6, 0, 24]

    # Root ragged input in defaults
    @pipefunc(output_name="out", mapspec="items[i, j*] -> out[i, j*]")
    def inc(items: int = [[1, 2], [3]]) -> int:  # type: ignore[assignment]
        return items + 1

    p_def = Pipeline([inc])
    r_def = p_def.map({}, parallel=False, storage="dict")
    assert r_def["out"].output.to_list() == [[2, 3], [4]]


def test_fixed_indices_on_parent_and_broadcast_axes() -> None:
    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        return doc.split()

    @pipefunc(output_name="resp", mapspec="chunks[i, j*], prompt[k] -> resp[i, j*, k]")
    def apply(chunks: str, prompt: str) -> str:
        return f"{prompt}:{chunks}"

    @pipefunc(output_name="summary", mapspec="resp[i, :, k] -> summary[i, k]")
    def summarize(resp: np.ndarray) -> int:
        return len(resp)

    pipeline = Pipeline([split, apply, summarize])
    inputs = {"doc": ["a b", "c", "d e f"], "prompt": ["P0", "P1"]}

    # Integer fixed index on parent axis + broadcast axis
    r_int = pipeline.map(
        inputs,
        fixed_indices={"i": 2, "k": 1},
        parallel=False,
        storage="dict",
    )
    assert r_int["chunks"].output[2].tolist() == ["d", "e", "f"]
    assert r_int["resp"].output[2, :, 1].tolist() == ["P1:d", "P1:e", "P1:f"]
    assert r_int["summary"].output[2, 1] == 3

    # Slice fixed index on parent axis
    r_slice = pipeline.map(
        inputs,
        fixed_indices={"i": slice(0, 2)},
        parallel=False,
        storage="dict",
    )
    assert r_slice["chunks"].output[0].tolist() == ["a", "b"]
    assert r_slice["chunks"].output[1].tolist() == ["c"]
    assert r_slice["summary"].output[0, 0] == 2
    assert r_slice["summary"].output[1, 1] == 1


# ===========================================================================
# 4. Runners, Executors, Storage Backends, Empty Rows & total == 0
# ===========================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize("docs", [["a b", "", "c d e"], ["", ""]])
@pytest.mark.parametrize("strategy", ["generation", "eager"])
async def test_all_four_runners_mixed_and_all_empty(
    tmp_path: Path,
    docs: list[str],
    strategy: str,
) -> None:
    pipeline = _make_basic_pipeline()
    expected_chunks = [d.split() for d in docs]
    expected_emb = [[len(w) for w in row] for row in expected_chunks]
    expected_summary = [sum(row) for row in expected_emb]

    # Sync runner (run_map / run_map_eager)
    if strategy == "generation":
        r_sync = run_map(
            pipeline,
            {"doc": docs},
            run_folder=tmp_path / "sync",
            parallel=False,
            storage="dict",
        )
    else:
        r_sync = pipeline.map(
            {"doc": docs},
            run_folder=tmp_path / "sync",
            parallel=False,
            storage="dict",
            scheduling_strategy="eager",
        )
    assert r_sync["chunks"].output.to_list() == expected_chunks
    assert r_sync["emb"].output.to_list() == expected_emb
    assert r_sync["summary"].output.tolist() == expected_summary

    # Async runner (run_map_async / run_map_eager_async)
    with ThreadPoolExecutor(max_workers=2) as ex:
        if strategy == "generation":
            async_map = run_map_async(
                pipeline,
                {"doc": docs},
                run_folder=tmp_path / "async",
                executor=ex,
                storage="dict",
            )
        else:
            async_map = pipeline.map_async(
                {"doc": docs},
                run_folder=tmp_path / "async",
                executor=ex,
                storage="dict",
                scheduling_strategy="eager",
            )
        r_async = await async_map.task
    assert r_async["chunks"].output.to_list() == expected_chunks
    assert r_async["emb"].output.to_list() == expected_emb
    assert r_async["summary"].output.tolist() == expected_summary


@pytest.mark.parametrize("executor_kind", ["none", "thread", "process"])
def test_all_three_executors(tmp_path: Path, executor_kind: str) -> None:
    pipeline = _make_basic_pipeline()
    inputs = {"doc": ["alpha beta", "", "gamma"]}
    if executor_kind == "none":
        results = pipeline.map(
            inputs,
            run_folder=tmp_path,
            parallel=False,
            storage="file_array",
        )
    elif executor_kind == "thread":
        with ThreadPoolExecutor(max_workers=2) as ex:
            results = pipeline.map(
                inputs,
                run_folder=tmp_path,
                executor=ex,
                storage="file_array",
            )
    else:
        with ProcessPoolExecutor(max_workers=2) as ex:
            results = pipeline.map(
                inputs,
                run_folder=tmp_path,
                executor=ex,
                storage="file_array",
            )
    assert results["chunks"].output.to_list() == [["alpha", "beta"], [], ["gamma"]]
    assert results["emb"].output.to_list() == [[5, 4], [], [5]]
    assert results["summary"].output.tolist() == [9, 0, 5]


_ALL_STORAGES = [
    "dict",
    "file_array",
    "shared_memory_dict",
    *(["zarr_file_array", "zarr_memory", "zarr_shared_memory"] if has_zarr else []),
]


@pytest.mark.parametrize("storage", _ALL_STORAGES)
@pytest.mark.parametrize("docs", [["hi there", "", "z"], ["", ""]])
def test_all_storage_backends_and_total_zero(
    tmp_path: Path,
    storage: str,
    docs: list[str],
) -> None:
    pipeline = _make_basic_pipeline()
    results = pipeline.map(
        {"doc": docs},
        run_folder=tmp_path,
        parallel=False,
        storage=storage,
    )
    expected_chunks = [d.split() for d in docs]
    expected_emb = [[len(w) for w in row] for row in expected_chunks]
    expected_summary = [sum(row) for row in expected_emb]

    assert results["chunks"].output.to_list() == expected_chunks
    assert results["emb"].output.to_list() == expected_emb
    assert results["summary"].output.tolist() == expected_summary

    # Verify disk loading returns RaggedArray for ragged outputs
    loaded_chunks = load_outputs("chunks", run_folder=tmp_path)
    loaded_all = load_all_outputs(run_folder=tmp_path)
    assert isinstance(loaded_chunks, RaggedArray)
    assert isinstance(loaded_all["emb"], RaggedArray)
    assert loaded_chunks.to_list() == expected_chunks
    assert loaded_all["emb"].to_list() == expected_emb
    assert loaded_all["summary"].tolist() == expected_summary


@pytest.mark.parametrize("storage", ["file_array", *(["zarr_file_array"] if has_zarr else [])])
def test_return_results_false_with_process_pool_and_load(tmp_path: Path, storage: str) -> None:
    pipeline = _make_basic_pipeline()
    with ProcessPoolExecutor(max_workers=2) as ex:
        ret = pipeline.map(
            {"doc": ["hello world", "", "ok"]},
            run_folder=tmp_path,
            executor=ex,
            storage=storage,
            return_results=False,
        )
    assert ret == {}
    chunks, emb, summary = load_outputs("chunks", "emb", "summary", run_folder=tmp_path)
    assert isinstance(chunks, RaggedArray)
    assert isinstance(emb, RaggedArray)
    assert chunks.to_list() == [["hello", "world"], [], ["ok"]]
    assert emb.to_list() == [[5, 5], [], [2]]
    assert summary.tolist() == [10, 0, 2]

    all_out = load_all_outputs(run_folder=tmp_path)
    assert all_out["chunks"] == chunks
    assert all_out["emb"] == emb
    assert all_out["summary"].tolist() == [10, 0, 2]


def test_show_progress_headless_and_total_zero(tmp_path: Path) -> None:
    pipeline = _make_basic_pipeline()
    r1 = pipeline.map(
        {"doc": ["a b", "", "c"]},
        run_folder=tmp_path / "nonempty",
        parallel=False,
        storage="dict",
        show_progress="headless",
    )
    assert r1["summary"].output.tolist() == [2, 0, 1]

    r2 = pipeline.map(
        {"doc": ["", ""]},
        run_folder=tmp_path / "empty",
        parallel=False,
        storage="dict",
        show_progress="headless",
    )
    assert r2["chunks"].output.total == 0
    assert r2["summary"].output.tolist() == [0, 0]


# ===========================================================================
# 5. Persistence & Resume Validation
# ===========================================================================


def test_resume_after_consumer_partial_failure_and_full_resume(tmp_path: Path) -> None:
    calls: dict[str, int] = {"split": 0, "embed": 0}
    should_fail = {"flag": True}

    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        calls["split"] += 1
        return doc.split()

    @pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
    def embed(chunks: str) -> int:
        calls["embed"] += 1
        if should_fail["flag"] and chunks == "BOOM":
            msg = "transient failure"
            raise RuntimeError(msg)
        return len(chunks)

    @pipefunc(output_name="summary", mapspec="emb[i, :] -> summary[i]")
    def summarize(emb: np.ndarray) -> int:
        return int(np.sum(emb))

    pipeline = Pipeline([split, embed, summarize])
    inputs = {"doc": ["ok fine", "BOOM last"]}

    with pytest.raises(RuntimeError, match="transient failure"):
        pipeline.map(inputs, run_folder=tmp_path, parallel=False, storage="file_array")

    assert calls["split"] == 2
    assert calls["embed"] == 3  # ok, fine succeeded; BOOM failed

    # Resume with failure cleared: producer and completed consumer items must not rerun
    should_fail["flag"] = False
    resumed = pipeline.map(
        inputs,
        run_folder=tmp_path,
        parallel=False,
        storage="file_array",
        resume=True,
    )
    assert calls["split"] == 2  # producer NOT re-run
    assert calls["embed"] == 5  # only BOOM and last ran (3 + 2)
    assert resumed["emb"].output.to_list() == [[2, 4], [4, 4]]
    assert resumed["summary"].output.tolist() == [6, 8]

    # Full resume on completed run does zero extra work
    resumed_again = pipeline.map(
        inputs,
        run_folder=tmp_path,
        parallel=False,
        storage="file_array",
        resume=True,
    )
    assert calls["split"] == 2
    assert calls["embed"] == 5
    assert resumed_again["summary"].output.tolist() == [6, 8]


def test_resume_legacy_run_info_without_ragged_layouts(tmp_path: Path) -> None:
    @pipefunc(output_name="y", mapspec="x[i] -> y[i]")
    def double(x: int) -> int:
        return 2 * x

    pipeline = Pipeline([double])
    pipeline.map({"x": [1, 2, 3]}, run_folder=tmp_path, parallel=False, storage="file_array")

    # Strip `ragged_layouts` to simulate legacy run_info.json
    info_path = RunInfo.path(tmp_path)
    raw = json.loads(info_path.read_text())
    raw.pop("ragged_layouts", None)
    info_path.write_text(json.dumps(raw))

    loaded = RunInfo.load(tmp_path)
    assert loaded.ragged_layouts == {}

    resumed = pipeline.map(
        {"x": [1, 2, 3]},
        run_folder=tmp_path,
        parallel=False,
        storage="file_array",
        resume=True,
    )
    assert resumed["y"].output.tolist() == [2, 4, 6]


def test_resume_refuses_layout_or_length_mismatch(tmp_path: Path) -> None:
    @pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
    def double(chunks: int) -> int:
        return chunks * 2

    pipeline = Pipeline([double])
    pipeline.map(
        {"chunks": [[1, 2], [3]]},
        run_folder=tmp_path,
        parallel=False,
        storage="file_array",
    )

    # Same total (3) and parent_shape (2,), different CSR offsets ([2, 1] vs [1, 2])
    with pytest.raises(ValueError, match="offsets"):
        pipeline.map(
            {"chunks": [[1], [2, 3]]},
            run_folder=tmp_path,
            parallel=False,
            storage="file_array",
            resume=True,
            resume_validation="skip",
        )

    # Different parent_shape
    with pytest.raises(ValueError, match=r"parent_shape|Shapes"):
        pipeline.map(
            {"chunks": [[1], [2], [3]]},
            run_folder=tmp_path,
            parallel=False,
            storage="file_array",
            resume=True,
            resume_validation="skip",
        )


# ===========================================================================
# 6. Error Handling ("raise" and "continue")
# ===========================================================================


def test_error_handling_continue_propagates_error_parent_vs_valid_empty_row() -> None:
    reducer_seen: list[list[Any]] = []

    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        if doc == "FAIL":
            msg = "bad doc"
            raise ValueError(msg)
        return doc.split()

    @pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
    def embed(chunks: str) -> int:
        return len(chunks)

    @pipefunc(output_name="summary", mapspec="emb[i, :] -> summary[i]")
    def summarize(emb: np.ndarray) -> int:
        reducer_seen.append(emb.tolist())
        return int(np.sum(emb))

    @pipefunc(output_name="whole_count")
    def whole_count(emb: RaggedArray) -> int:
        return emb.total

    pipeline = Pipeline([split, embed, summarize, whole_count])
    inputs = {"doc": ["ok hi", "", "FAIL", "yes"]}

    # error_handling="raise" raises directly
    with pytest.raises(ValueError, match="bad doc"):
        pipeline.map(inputs, parallel=False, storage="dict", error_handling="raise")

    # error_handling="continue" isolates failed parent into 1-slot error entry,
    # while valid empty row `""` STILL runs reducer on empty array []!
    reducer_seen.clear()
    results = pipeline.map(inputs, parallel=False, storage="dict", error_handling="continue")

    chunks = results["chunks"].output
    emb = results["emb"].output
    summary = results["summary"].output
    whole = results["whole_count"].output

    assert isinstance(chunks, RaggedArray)
    assert chunks.error_parents == (2,)
    assert chunks.contains_error
    assert isinstance(chunks[2], ErrorSnapshot)
    assert chunks[0].tolist() == ["ok", "hi"]
    assert chunks[1].tolist() == []
    assert chunks[3].tolist() == ["yes"]

    assert isinstance(emb, RaggedArray)
    assert emb.error_parents == (2,)
    assert isinstance(emb[2], PropagatedErrorSnapshot)
    assert emb[0].tolist() == [2, 2]
    assert emb[1].tolist() == []
    assert emb[3].tolist() == [3]

    # Reducer ran on parents 0, 1 (empty!), and 3; parent 2 got PropagatedErrorSnapshot
    assert reducer_seen == [[2, 2], [], [3]]
    assert summary[0] == 4
    assert summary[1] == 0
    assert isinstance(summary[2], PropagatedErrorSnapshot)
    assert summary[3] == 3

    # Non-mapspec downstream received PropagatedErrorSnapshot via error scanning
    assert isinstance(whole, PropagatedErrorSnapshot)


def test_error_handling_continue_consumer_element_error() -> None:
    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        return doc.split()

    @pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
    def embed(chunks: str) -> int:
        if chunks == "BAD":
            msg = "bad chunk"
            raise ValueError(msg)
        return len(chunks)

    @pipefunc(output_name="summary", mapspec="emb[i, :] -> summary[i]")
    def summarize(emb: np.ndarray) -> int:
        return int(np.sum(emb))

    pipeline = Pipeline([split, embed, summarize])
    results = pipeline.map(
        {"doc": ["good word", "ok BAD", "fine"]},
        parallel=False,
        storage="dict",
        error_handling="continue",
    )
    emb = results["emb"].output
    summary = results["summary"].output
    assert emb.contains_error
    assert emb[0].tolist() == [4, 4]
    assert emb[1, 0] == 2
    assert isinstance(emb[1, 1], ErrorSnapshot)
    assert emb[2].tolist() == [4]
    assert summary[0] == 8
    assert isinstance(summary[1], PropagatedErrorSnapshot)
    assert summary[2] == 4


# ===========================================================================
# 7. xarray Dataset & Relational DataFrame Join (pandas & polars)
# ===========================================================================


@pytest.mark.parametrize("backend", ["pandas", *(["polars"] if has_polars else [])])
def test_xarray_and_dataframe_no_cartesian_blowup(tmp_path: Path, backend: str) -> None:
    pipeline = _make_basic_pipeline()
    docs = ["hello world", "a b c", "single"]  # lengths [2, 3, 1], total=6, N=3
    results = pipeline.map({"doc": docs}, run_folder=tmp_path, parallel=False, storage="file_array")

    # 1. Verify xarray Dataset structure (from results AND from run_folder)
    ds_res = results.to_xarray()
    ds_disk = load_xarray_dataset(run_folder=tmp_path)
    for ds in (ds_res, ds_disk):
        assert "i:j*" in ds.dims
        assert ds.sizes["i:j*"] == 6
        assert ds.sizes["i"] == 3
        assert "doc:j" in ds.coords
        assert "doc" in ds.coords
        assert ds["chunks"].dims == ("i:j*",)
        assert ds["emb"].dims == ("i:j*",)
        assert ds["summary"].dims == ("i",)

    # Also verify single DataArray via load_xarray
    da = load_xarray("emb", pipeline.mapspecs(), {"doc": docs}, run_folder=tmp_path)
    assert da.dims == ("i:j*",)
    assert da.to_numpy().tolist() == [5, 5, 1, 1, 1, 6]

    # 2. Verify DataFrame has EXACTLY total=6 rows (NOT total * N = 18!)
    df_res = results.to_dataframe(backend=backend)
    df_disk = load_dataframe(run_folder=tmp_path, backend=backend)
    for df in (df_res, df_disk):
        assert len(df) == 6
        if backend == "pandas":
            assert set(df.columns) == {"doc", "j", "chunks", "emb", "summary"}
            assert df["doc"].tolist() == [
                "hello world",
                "hello world",
                "a b c",
                "a b c",
                "a b c",
                "single",
            ]
            assert df["j"].tolist() == [0, 1, 0, 1, 2, 0]
            assert df["chunks"].tolist() == ["hello", "world", "a", "b", "c", "single"]
            assert df["emb"].tolist() == [5, 5, 1, 1, 1, 6]
            assert df["summary"].tolist() == [10, 10, 3, 3, 3, 6]
        else:
            assert set(df.columns) == {"doc", "j", "chunks", "emb", "summary"}
            assert df["j"].to_list() == [0, 1, 0, 1, 2, 0]
            assert df["chunks"].to_list() == ["hello", "world", "a", "b", "c", "single"]
            assert df["summary"].to_list() == [10, 10, 3, 3, 3, 6]


@pytest.mark.parametrize("backend", ["pandas", *(["polars"] if has_polars else [])])
def test_dataframe_mixed_empty_and_total_zero(tmp_path: Path, backend: str) -> None:
    pipeline = _make_basic_pipeline()

    # Mixed empty + non-empty: ["a b", "", "c"] -> total=3 + 1 empty parent = 4 rows (NOT 3*3=9!)
    r_mixed = pipeline.map(
        {"doc": ["a b", "", "c"]},
        run_folder=tmp_path / "mixed",
        parallel=False,
        storage="file_array",
    )
    df_mixed = r_mixed.to_dataframe(backend=backend)
    assert len(df_mixed) == 4
    if backend == "pandas":
        assert df_mixed["doc"].tolist() == ["a b", "a b", "", "c"]
        assert df_mixed["summary"].tolist() == [2, 2, 0, 1]
        assert pd.isna(df_mixed["chunks"].iloc[2])
        assert pd.isna(df_mixed["j"].iloc[2])
    else:
        assert df_mixed["doc"].to_list() == ["a b", "a b", "", "c"]
        assert df_mixed["summary"].to_list() == [2, 2, 0, 1]
        assert df_mixed["chunks"].to_list() == ["a", "b", None, "c"]

    # All-empty (total == 0) WITH parent-level summary -> 2 parent rows preserved
    r_zero = pipeline.map(
        {"doc": ["", ""]},
        run_folder=tmp_path / "zero",
        parallel=False,
        storage="file_array",
    )
    df_zero_all = r_zero.to_dataframe(backend=backend)
    assert len(df_zero_all) == 2
    if backend == "pandas":
        assert df_zero_all["summary"].tolist() == [0, 0]
        assert df_zero_all["chunks"].isna().all()
    else:
        assert df_zero_all["summary"].to_list() == [0, 0]
        assert df_zero_all["chunks"].to_list() == [None, None]

    # All-empty (total == 0) ONLY ragged outputs -> 0 rows with expected columns
    df_zero_rag = load_dataframe("chunks", "emb", run_folder=tmp_path / "zero", backend=backend)
    assert len(df_zero_rag) == 0
    assert set(df_zero_rag.columns) == {"doc", "j", "chunks", "emb"}


def test_dataframe_duplicate_and_unhashable_parent_coords() -> None:
    # Duplicate parent values must join by parent position, NOT duplicate-Cartesian
    pipeline = _make_basic_pipeline()
    results = pipeline.map({"doc": ["a b", "a b"]}, parallel=False, storage="dict")
    df = results.to_dataframe()
    assert len(df) == 4  # NOT 8!
    assert df["j"].tolist() == [0, 1, 0, 1]
    assert df["summary"].tolist() == [2, 2, 2, 2]

    # Unhashable parent values (lists) must not fail during MultiIndex or join
    @pipefunc(output_name="items", mapspec="xs[i] -> items[i, j*]")
    def expand(xs: list[int]) -> list[int]:
        return [v * 10 for v in xs]

    @pipefunc(output_name="total", mapspec="items[i, :] -> total[i]")
    def agg(items: np.ndarray) -> int:
        return int(np.sum(items))

    p_unhash = Pipeline([expand, agg])
    r_unhash = p_unhash.map({"xs": [[1, 2], [3]]}, parallel=False, storage="dict")
    df_unhash = r_unhash.to_dataframe()
    assert len(df_unhash) == 3
    assert df_unhash["items"].tolist() == [10, 20, 30]
    assert df_unhash["total"].tolist() == [30, 30, 30]


@pytest.mark.parametrize("backend", ["pandas", *(["polars"] if has_polars else [])])
def test_xarray_dataframe_multi_parent_broadcast_internal_and_root_ragged(
    tmp_path: Path,
    backend: str,
) -> None:
    # 1. Multi-parent: y[a, b, j*] + s[a, b]
    @pipefunc(output_name="y", mapspec="a_in[a], b_in[b] -> y[a, b, j*]")
    def prod_2d(a_in: int, b_in: int) -> list[int]:
        return [a_in * 10 + b_in + k for k in range(a_in + b_in)]

    @pipefunc(output_name="s", mapspec="y[a, b, :] -> s[a, b]")
    def red_2d(y: np.ndarray) -> int:
        return int(np.sum(y))

    p_mp = Pipeline([prod_2d, red_2d])
    r_mp = p_mp.map({"a_in": [1, 2], "b_in": [1, 2]}, parallel=False, storage="dict")
    ds_mp = r_mp.to_xarray()
    assert "a:b:j*" in ds_mp.dims
    total_mp = r_mp["y"].output.total  # (1+1)+(1+2)+(2+1)+(2+2) = 12
    assert ds_mp.sizes["a:b:j*"] == total_mp
    df_mp = r_mp.to_dataframe(backend=backend)
    assert len(df_mp) == total_mp  # NOT 12 * 4 = 48!

    # 2. Extra broadcast axis: resp[i, j*, k] + summary[i, k]
    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        return doc.split()

    @pipefunc(output_name="resp", mapspec="chunks[i, j*], prompt[k] -> resp[i, j*, k]")
    def apply(chunks: str, prompt: str) -> str:
        return f"{prompt}:{chunks}"

    @pipefunc(output_name="summary", mapspec="resp[i, :, k] -> summary[i, k]")
    def red_bc(resp: np.ndarray) -> int:
        return len(resp)

    p_bc = Pipeline([split, apply, red_bc])
    r_bc = p_bc.map(
        {"doc": ["a b", "c d e"], "prompt": ["P0", "P1"]},
        parallel=False,
        storage="dict",
    )
    ds_bc = r_bc.to_xarray()
    assert ds_bc["resp"].dims == ("i:j*", "k")
    df_bc = r_bc.to_dataframe(backend=backend)
    assert len(df_bc) == 5 * 2  # total * len(k), NOT 5 * 2 * 2!
    assert set(df_bc.columns) == {"doc", "j", "prompt", "chunks", "resp", "summary"}

    # 3. Consumer internal_shape: vec[i, j*, d] + summary[i]
    @pipefunc(output_name="vec", mapspec="chunks[i, j*] -> vec[i, j*, d]", internal_shape=(3,))
    def make_vec(chunks: str) -> list[int]:
        return [len(chunks), 0, 1]

    @pipefunc(output_name="count", mapspec="chunks[i, :] -> count[i]")
    def count_chunks(chunks: np.ndarray) -> int:
        return len(chunks)

    p_int = Pipeline([split, make_vec, count_chunks])
    r_int = p_int.map({"doc": ["hi there", "z"]}, parallel=False, storage="dict")
    ds_int = r_int.to_xarray()
    assert ds_int["vec"].dims == ("i:j*", "d")
    df_int = r_int.to_dataframe(backend=backend)
    assert len(df_int) == 3 * 3  # total * D, NOT 3 * 3 * 2!

    # 4. Root ragged input -> consumer + reducer (from results AND run_folder)
    @pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
    def dbl(chunks: int) -> int:
        return chunks * 2

    @pipefunc(output_name="total", mapspec="emb[i, :] -> total[i]")
    def tot(emb: np.ndarray) -> int:
        return int(np.sum(emb))

    p_root = Pipeline([dbl, tot])
    raw_inputs = {"chunks": [[1, 2], [3]]}
    r_root = p_root.map(
        raw_inputs,
        run_folder=tmp_path / "root",
        parallel=False,
        storage="file_array",
    )
    ds_root = xarray_dataset_from_results(raw_inputs, r_root, p_root)
    assert "chunks" in ds_root.coords
    assert "i:j*" in ds_root.dims
    df_root = r_root.to_dataframe(backend=backend)
    df_root_disk = load_dataframe(run_folder=tmp_path / "root", backend=backend)
    assert len(df_root) == 3
    assert len(df_root_disk) == 3
    assert set(df_root.columns) == {"i", "j", "chunks", "emb", "total"}


def test_xarray_dataframe_dynamic_upstream_and_two_ragged_dims() -> None:
    # Dynamic upstream intermediate `... -> x[i]` feeding ragged producer + two ragged dims on `i`
    @pipefunc(output_name="x", mapspec="... -> x[i]")
    def gen(n: int) -> list[int]:
        return list(range(1, n + 1))

    @pipefunc(output_name="a", mapspec="x[i] -> a[i, j*]")
    def prod_a(x: int) -> list[int]:
        return [x] * x

    @pipefunc(output_name="b", mapspec="x[i] -> b[i, k*]")
    def prod_b(x: int) -> list[int]:
        return [x * 10]

    @pipefunc(output_name="total_a")
    def total_a(a: RaggedArray) -> int:
        return a.total

    pipeline = Pipeline([gen, prod_a, prod_b, total_a])
    results = pipeline.map({"n": 3}, parallel=False, storage="dict")
    ds = results.to_xarray()
    assert "i:j*" in ds.dims
    assert "i:k*" in ds.dims
    df = results.to_dataframe()
    assert "x_x" not in df.columns
    assert "x_y" not in df.columns
    assert len(df) == 1 + 2 + 3  # sum_i (len_a[i] * len_b[i]), NOT 6 * 3 * 3!
    assert df["total_a"].tolist() == [6] * 6


def test_xarray_dataframe_mixed_coord_non_mapspec_ragged_and_root_join(tmp_path: Path) -> None:
    # Mixed (parent, broadcast) input `weights[i, k]` + non-mapspec output returning RaggedArray
    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        return doc.split()

    @pipefunc(
        output_name="weighted",
        mapspec="chunks[i, j*], weights[i, k] -> weighted[i, j*, k]",
    )
    def weight(chunks: str, weights: float) -> float:
        return len(chunks) * weights

    @pipefunc(output_name="raw_copy")
    def passthrough(chunks: RaggedArray) -> RaggedArray:
        return chunks

    pipeline = Pipeline([split, weight, passthrough])
    inputs = {"doc": ["hi there", "z"], "weights": np.array([[1.0, 2.0], [3.0, 4.0]])}
    run_folder = tmp_path / "mixed_coord"
    results = pipeline.map(inputs, run_folder=run_folder, parallel=False, storage="file_array")

    da = load_xarray("weighted", pipeline.mapspecs(), inputs, run_folder=run_folder)
    assert da.dims == ("i:j*", "k")
    assert "weights" in da.coords

    ds = results.to_xarray()
    assert ds["weighted"].dims == ("i:j*", "k")
    assert ds["raw_copy"].dims == ()

    df = results.to_dataframe()
    assert len(df) == 3 * 2  # total(3) * K(2)
    assert isinstance(df["raw_copy"].iloc[0], RaggedArray)

    # Root ragged input joined with parent-level regular input `meta[i]`
    @pipefunc(output_name="score", mapspec="chunks[i, j*], meta[i] -> score[i, j*]")
    def score(chunks: int, meta: int) -> int:
        return chunks + meta

    p_root_join = Pipeline([score])
    r_join = p_root_join.map(
        {"chunks": [[1, 2], [], [3]], "meta": [10, 20, 30]},
        parallel=False,
        storage="dict",
    )
    assert r_join["score"].output.to_list() == [[11, 12], [], [33]]
    df_join = r_join.to_dataframe()
    assert len(df_join) == 3  # 2 + 0 + 1 (no parent-only data var)
    assert df_join["score"].tolist() == [11, 12, 33]


# ---------------------------------------------------------------------------
# Stage 1 review regression tests (blockers #1-#10 + RaggedLayout pickle size)
# ---------------------------------------------------------------------------


def test_fix1_staging_outside_outputs_no_sibling_collision(tmp_path: Path) -> None:
    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        return doc.split()

    @pipefunc(output_name="__ragged_staging_chunks", mapspec="doc[i] -> __ragged_staging_chunks[i]")
    def sibling(doc: str) -> int:
        return len(doc)

    pipeline = Pipeline([split, sibling])
    pipeline.map(
        {"doc": ["a b", "c"]},
        run_folder=tmp_path,
        storage="file_array",
        return_results=False,
        parallel=False,
    )
    chunks, sib = load_outputs("chunks", "__ragged_staging_chunks", run_folder=tmp_path)
    assert isinstance(chunks, RaggedArray)
    assert chunks.to_list() == [["a", "b"], ["c"]]
    assert sib.tolist() == [3, 1]
    assert not (tmp_path / "_ragged_staging").exists()


def test_fix1_atomic_staging_failure_and_resume(tmp_path: Path) -> None:
    class _Unpickleable:
        def __reduce__(self) -> tuple[Any, ...]:
            msg = "intentional pickle failure"
            raise RuntimeError(msg)

    fail_flag = {"fail": True}
    calls: list[int] = []

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def produce(x: int) -> list[Any]:
        calls.append(x)
        if x == 1 and fail_flag["fail"]:
            return [_Unpickleable()]
        return [x * 10, x * 10 + 1]

    pipeline = Pipeline([produce])
    with pytest.raises(RuntimeError, match="intentional pickle failure"):
        pipeline.map(
            {"x": [0, 1]},
            run_folder=tmp_path,
            storage="file_array",
            return_results=False,
            parallel=False,
        )

    staging_root = tmp_path / "_ragged_staging"
    assert staging_root.exists()
    staged_files = list(staging_root.rglob("*.cloudpickle"))
    tmp_files = list(staging_root.rglob("*.tmp"))
    assert len(staged_files) == 1
    assert staged_files[0].name == "0.cloudpickle"
    assert tmp_files == []

    fail_flag["fail"] = False
    pipeline.map(
        {"x": [0, 1]},
        run_folder=tmp_path,
        storage="file_array",
        return_results=False,
        resume=True,
        parallel=False,
    )
    assert calls == [0, 1, 1]
    chunks = load_outputs("chunks", run_folder=tmp_path)
    assert isinstance(chunks, RaggedArray)
    assert chunks.to_list() == [[0, 1], [10, 11]]
    assert not staging_root.exists()


def test_fix2_resume_refuses_expanding_fixed_indices(tmp_path: Path) -> None:
    calls: list[int] = []

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def produce(x: int) -> list[int]:
        calls.append(x)
        return [x] * x

    @pipefunc(output_name="doubled", mapspec="chunks[i, j*] -> doubled[i, j*]")
    def double(chunks: int) -> int:
        return chunks * 2

    pipeline = Pipeline([produce, double])
    res1 = pipeline.map(
        {"x": [1, 2]},
        fixed_indices={"i": 0},
        run_folder=tmp_path,
        storage="file_array",
        parallel=False,
    )
    assert res1["chunks"].output.to_list() == [[1], []]
    assert res1["doubled"].output.to_list() == [[2], []]
    assert calls == [1]

    # Resuming with the same subset works cleanly without recomputing
    res2 = pipeline.map(
        {"x": [1, 2]},
        fixed_indices={"i": 0},
        run_folder=tmp_path,
        storage="file_array",
        resume=True,
        parallel=False,
    )
    assert res2["doubled"].output.to_list() == [[2], []]
    assert calls == [1]

    # Resuming without fixed_indices (expanding parents) must raise cleanly
    with pytest.raises(ValueError, match="expanded `fixed_indices`"):
        pipeline.map(
            {"x": [1, 2]},
            run_folder=tmp_path,
            storage="file_array",
            resume=True,
            parallel=False,
        )

    # Resuming with a different uncomputed parent must also raise
    with pytest.raises(ValueError, match="expanded `fixed_indices`"):
        pipeline.map(
            {"x": [1, 2]},
            fixed_indices={"i": 1},
            run_folder=tmp_path,
            storage="file_array",
            resume=True,
            parallel=False,
        )


def test_fix3_independent_branches_sharing_axis_label(tmp_path: Path) -> None:
    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def split(x: int) -> list[int]:
        return list(range(x))

    @pipefunc(output_name="doubled", mapspec="chunks[i, j*] -> doubled[i, j*]")
    def double(chunks: int) -> int:
        return chunks * 2

    @pipefunc(output_name="reg", mapspec="v[i] -> reg[i]")
    def scale(v: int) -> int:
        return v * 10

    pipeline = Pipeline([split, double, scale])
    res = pipeline.map(
        {"x": [1, 2], "v": [3]},
        run_folder=tmp_path,
        storage="file_array",
        parallel=False,
    )
    assert res["chunks"].output.to_list() == [[0], [0, 1]]
    assert res["doubled"].output.to_list() == [[0], [0, 2]]
    assert res["reg"].output.tolist() == [30]

    # Resuming with independent branches must also avoid global axis collision
    res_resume = pipeline.map(
        {"x": [1, 2], "v": [3]},
        run_folder=tmp_path,
        storage="file_array",
        resume=True,
        parallel=False,
    )
    assert res_resume["doubled"].output.to_list() == [[0], [0, 2]]
    assert res_resume["reg"].output.tolist() == [30]

    # Joining two mismatched inputs in the SAME MapSpec must still raise
    @pipefunc(output_name="bad", mapspec="x[i], v[i] -> bad[i, j*]")
    def bad_join(x: int, v: int) -> list[int]:
        return [x + v]

    with pytest.raises(ValueError, match="Dimension mismatch"):
        Pipeline([bad_join]).map({"x": [1, 2], "v": [3]}, parallel=False, storage="dict")


def test_fix4_continue_mode_ragged_join_with_failed_and_empty_parent() -> None:
    @pipefunc(output_name="left", mapspec="x[i] -> left[i, j*]")
    def prod_left(x: int) -> list[int]:
        if x == 0:
            msg = "left boom"
            raise ValueError(msg)
        return [x] * x

    @pipefunc(output_name="right", mapspec="x[i] -> right[i, j*]")
    def prod_right(x: int) -> list[int]:
        return [x * 10] * x

    @pipefunc(output_name="joined", mapspec="left[i, j*], right[i, j*] -> joined[i, j*]")
    def join(left: int, right: int) -> int:
        return left + right

    pipeline = Pipeline([prod_left, prod_right, join])
    res = pipeline.map(
        {"x": [0, 2]},
        error_handling="continue",
        parallel=False,
        storage="dict",
    )
    joined = res["joined"].output
    assert isinstance(joined, RaggedArray)
    assert joined.error_parents == (0,)
    assert isinstance(joined[0], PropagatedErrorSnapshot)
    assert "left" in joined[0].error_info
    assert joined[1].tolist() == [22, 22]

    # Also test when the surviving input has non-zero length on the failed parent
    @pipefunc(output_name="right_nonempty", mapspec="x[i] -> right_nonempty[i, j*]")
    def prod_right_nonempty(x: int) -> list[int]:
        return [99, 98, 97] if x == 0 else [x * 10] * x

    @pipefunc(
        output_name="joined2",
        mapspec="left[i, j*], right_nonempty[i, j*] -> joined2[i, j*]",
    )
    def join2(left: int, right_nonempty: int) -> int:
        return left + right_nonempty

    res2 = Pipeline([prod_left, prod_right_nonempty, join2]).map(
        {"x": [0, 2]},
        error_handling="continue",
        parallel=False,
        storage="dict",
    )
    joined2 = res2["joined2"].output
    assert isinstance(joined2, RaggedArray)
    assert joined2.error_parents == (0,)
    assert isinstance(joined2[0], PropagatedErrorSnapshot)
    assert joined2[1].tolist() == [22, 22]

    # Valid-parent length mismatch must still raise ValueError
    @pipefunc(output_name="right_bad", mapspec="x[i] -> right_bad[i, j*]")
    def prod_right_bad(x: int) -> list[int]:
        return [1] * (x + 1)

    @pipefunc(
        output_name="joined_bad",
        mapspec="left[i, j*], right_bad[i, j*] -> joined_bad[i, j*]",
    )
    def join_bad(left: int, right_bad: int) -> int:
        return left + right_bad

    with pytest.raises(ValueError, match="incompatible ragged layouts"):
        Pipeline([prod_left, prod_right_bad, join_bad]).map(
            {"x": [0, 2]},
            error_handling="continue",
            parallel=False,
            storage="dict",
        )


@pytest.mark.parametrize("storage", ["dict", "file_array", "zarr_file_array"])
def test_fix5_dynamic_internal_shape_zero_selected_work(tmp_path: Path, storage: str) -> None:
    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def split(x: int) -> list[int]:
        return list(range(x))

    @pipefunc(
        output_name="out",
        mapspec="chunks[i, j*], v[k] -> out[k, i, j*, p]",
        internal_shape=("?",),
    )
    def expand(chunks: int, v: int) -> list[int]:
        return [chunks + v, chunks + v + 1, chunks + v + 2]

    pipeline = Pipeline([split, expand])
    rf_empty = None if storage == "dict" else tmp_path / f"{storage}_empty"
    res_empty = pipeline.map(
        {"x": [1, 2], "v": []},
        run_folder=rf_empty,
        storage=storage,
        parallel=False,
    )
    out_empty = res_empty["out"].output
    assert isinstance(out_empty, RaggedArray)
    assert out_empty.total == 3
    assert out_empty.shape == (0, 2, None, 0)
    assert out_empty.flat_data.shape == (3, 0, 0)

    rf_fixed = None if storage == "dict" else tmp_path / f"{storage}_fixed"
    res_fixed = pipeline.map(
        {"x": [1, 2], "v": [10, 20]},
        fixed_indices={"k": slice(0, 0)},
        run_folder=rf_fixed,
        storage=storage,
        parallel=False,
    )
    out_fixed = res_fixed["out"].output
    assert isinstance(out_fixed, RaggedArray)
    assert out_fixed.total == 3
    assert out_fixed.shape == (2, 2, None, 0)

    if rf_fixed is not None:
        ri = RunInfo.load(rf_fixed)
        assert ri.resolved_shapes["out"] == (3, 2, "?")
        # Resuming with real work resolves the true internal shape (3)
        res_resumed = pipeline.map(
            {"x": [1, 2], "v": [10, 20]},
            fixed_indices={"k": 0},
            run_folder=rf_fixed,
            storage=storage,
            resume=True,
            parallel=False,
        )
        out_resumed = res_resumed["out"].output
        assert isinstance(out_resumed, RaggedArray)
        assert out_resumed.shape == (2, 2, None, 3)
        assert out_resumed[0, 0].tolist() == [[10, 11, 12]]
        assert out_resumed[0, 1].tolist() == [[10, 11, 12], [11, 12, 13]]


def test_fix6_regular_producer_consumed_as_ragged_rejected() -> None:
    @pipefunc(output_name="chunks", mapspec="x[i, j] -> chunks[i, j]")
    def reg_prod(x: int) -> int:
        return x

    @pipefunc(output_name="out", mapspec="chunks[i, j*] -> out[i, j*]")
    def rag_cons(chunks: int) -> int:
        return chunks + 1

    with pytest.raises(ValueError, match="produced as a regular array"):
        Pipeline([reg_prod, rag_cons])

    # Producer without explicit mapspec (autogenerated regular mapspec) must also be rejected
    @pipefunc(output_name="auto_chunks", internal_shape=(2, 2))
    def auto_prod() -> np.ndarray:
        return np.zeros((2, 2), dtype=int)

    @pipefunc(output_name="auto_out", mapspec="auto_chunks[i, j*] -> auto_out[i, j*]")
    def auto_cons(auto_chunks: int) -> int:
        return auto_chunks + 1

    with pytest.raises(ValueError, match="produced as a regular array"):
        Pipeline([auto_prod, auto_cons])


def test_fix7_subpipeline_cut_and_parent_order(tmp_path: Path) -> None:
    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        return doc.split()

    @pipefunc(output_name="summary", mapspec="chunks[i, :] -> summary[i]")
    def summarize(chunks: np.ndarray) -> str:
        return "|".join(chunks.tolist())

    @pipefunc(output_name="total_count")
    def count_all(chunks: RaggedArray) -> int:
        return chunks.total

    full = Pipeline([split, summarize, count_all])
    full_res = full.map({"doc": ["a b", "", "c d e"]}, parallel=False, storage="dict")
    orig_chunks = full_res["chunks"].output
    assert isinstance(orig_chunks, RaggedArray)

    # Subpipeline cut at `chunks` has NO `*` in its mapspecs
    sub = full.subpipeline(inputs={"chunks"}, output_names={"summary", "total_count"})
    sub_res = sub.map(
        {"chunks": orig_chunks},
        run_folder=tmp_path,
        storage="file_array",
        parallel=False,
    )
    assert sub_res["summary"].output.tolist() == ["a|b", "", "c|d|e"]
    assert sub_res["total_count"].output == 5

    # Subpipeline cut at reducer only supports fixed_indices on parent axis
    sub_summary = full.subpipeline(inputs={"chunks"}, output_names={"summary"})
    sub_fixed = sub_summary.map(
        {"chunks": orig_chunks},
        fixed_indices={"i": 2},
        parallel=False,
        storage="dict",
    )
    assert sub_fixed["summary"].output[2] == "c|d|e"

    # Subpipeline resume + xarray
    sub_resumed = sub.map(
        {"chunks": orig_chunks},
        run_folder=tmp_path,
        storage="file_array",
        resume=True,
        parallel=False,
    )
    assert sub_resumed["summary"].output.tolist() == ["a|b", "", "c|d|e"]
    ds = sub_res.to_xarray()
    assert ds["summary"].to_numpy().tolist() == ["a|b", "", "c|d|e"]

    # Consumer output placing parent axis after ragged axis must be rejected
    with pytest.raises(ValueError, match="must precede ragged axis"):

        @pipefunc(output_name="bad_out", mapspec="chunks[i, j*] -> bad_out[j*, i]")
        def bad_order(chunks: str) -> int:
            return len(chunks)

    @pipefunc(output_name="chunks2d", mapspec="grid[a, b] -> chunks2d[a, b, j*]")
    def split2d(grid: int) -> list[int]:
        return [grid]

    @pipefunc(output_name="bad_out2d", mapspec="chunks2d[a, b, j*] -> bad_out2d[a, j*, b]")
    def bad_order2d(chunks2d: int) -> int:
        return chunks2d

    with pytest.raises(ValueError, match="cannot appear after ragged axis"):
        Pipeline([split2d, bad_order2d])

    # RaggedArray itself rejects parent axis after ragged axis
    with pytest.raises(ValueError, match="cannot appear after ragged axis"):
        RaggedArray(
            orig_chunks.flat_data,
            orig_chunks.layout,
            logical_axes=("j", "i"),
            extra_axes=(),
        )


def test_fix8_extra_axis_before_parent_to_list_and_awkward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        return doc.split()

    @pipefunc(output_name="resp", mapspec="chunks[i, j*], prompt[k] -> resp[k, i, j*]")
    def respond(chunks: str, prompt: str) -> str:
        return f"{prompt}:{chunks}"

    pipeline = Pipeline([split, respond])
    res = pipeline.map(
        {"doc": ["a b", "", "c"], "prompt": ["p0", "p1"]},
        parallel=False,
        storage="dict",
    )
    resp = res["resp"].output
    assert isinstance(resp, RaggedArray)
    assert resp.logical_axes == ("k", "i", "j")
    assert resp.extra_axes == ("k",)
    assert resp.shape == (2, 3, None)
    assert resp.to_list() == [
        [["p0:a", "p0:b"], [], ["p0:c"]],
        [["p1:a", "p1:b"], [], ["p1:c"]],
    ]

    # Cut at resp[k, i, j*] and validate fixed_indices on parent axis `i`
    @pipefunc(output_name="upper", mapspec="resp[k, i, j*] -> upper[k, i, j*]")
    def up(resp: str) -> str:
        return resp.upper()

    sub = Pipeline([up])
    sub_res = sub.map(
        {"resp": resp},
        fixed_indices={"i": 2},
        parallel=False,
        storage="dict",
    )
    assert sub_res["upper"].output[0, 2].tolist() == ["P0:C"]
    assert sub_res["upper"].output[1, 2].tolist() == ["P1:C"]

    # Verify to_awkward() fallback uses to_list() cleanly when extra axis precedes parent
    captured: list[Any] = []

    def _fake_array(data: Any) -> Any:
        captured.append(data)
        return ("fake_ak", data)

    fake_ak = types.SimpleNamespace(Array=_fake_array)
    monkeypatch.setattr("pipefunc.map._ragged.requires", lambda *_a, **_kw: None)
    monkeypatch.setattr("pipefunc.map._ragged.importlib.import_module", lambda _name: fake_ak)
    ak_val = resp.to_awkward()
    assert ak_val == ("fake_ak", resp.to_list())
    assert captured == [resp.to_list()]


def test_fix9_reserved_savez_output_names(tmp_path: Path) -> None:
    @pipefunc(output_name="file", mapspec="x[i] -> file[i, j*]")
    def make_file(x: int) -> list[int]:
        return list(range(x))

    @pipefunc(output_name="allow_pickle", mapspec="x[i] -> allow_pickle[i, j*]")
    def make_allow_pickle(x: int) -> list[int]:
        return [x * 10] * x

    pipeline = Pipeline([make_file, make_allow_pickle])
    res = pipeline.map(
        {"x": [1, 3]},
        run_folder=tmp_path,
        storage="file_array",
        parallel=False,
    )
    assert res["file"].output.to_list() == [[0], [0, 1, 2]]
    assert res["allow_pickle"].output.to_list() == [[10], [30, 30, 30]]

    loaded_file, loaded_ap = load_outputs("file", "allow_pickle", run_folder=tmp_path)
    assert loaded_file.to_list() == [[0], [0, 1, 2]]
    assert loaded_ap.to_list() == [[10], [30, 30, 30]]

    res_resume = pipeline.map(
        {"x": [1, 3]},
        run_folder=tmp_path,
        storage="file_array",
        resume=True,
        parallel=False,
    )
    assert res_resume["file"].output.to_list() == [[0], [0, 1, 2]]
    assert res_resume["allow_pickle"].output.to_list() == [[10], [30, 30, 30]]


def test_fix10_cached_generator_rejected_and_cached_list_reusable() -> None:
    @pipefunc(output_name="gen_out", mapspec="x[i] -> gen_out[i, j*]", cache=True)
    def gen_prod(x: int) -> Any:
        return (v for v in range(x))

    p_gen = Pipeline([gen_prod], cache_type="simple")
    with pytest.raises(TypeError, match="reusable sequence"):
        p_gen.map({"x": [2, 2]}, parallel=False, storage="dict")

    calls: list[int] = []

    @pipefunc(output_name="list_out", mapspec="x[i] -> list_out[i, j*]", cache=True)
    def list_prod(x: int) -> list[int]:
        calls.append(x)
        return [x, x + 1]

    p_list = Pipeline([list_prod], cache_type="simple")
    res = p_list.map({"x": [2, 2, 3, 2]}, parallel=False, storage="dict")
    assert calls == [2, 3]
    assert res["list_out"].output.to_list() == [[2, 3], [2, 3], [3, 4], [2, 3]]


def test_arch2_ragged_layout_pickle_stays_tiny_after_parent_indices() -> None:
    import cloudpickle

    layout = RaggedLayout.from_lengths(("i",), (20,), "j", [100_000] * 20)
    assert layout.total == 2_000_000
    size_before = len(cloudpickle.dumps(layout))
    # Populate the 16 MB cached parent_indices array
    parent_indices = layout.parent_indices
    assert len(parent_indices) == 2_000_000
    dumped = cloudpickle.dumps(layout)
    size_after = len(dumped)
    assert size_before < 4096
    assert size_after < 4096
    reloaded = cloudpickle.loads(dumped)
    assert reloaded == layout
    assert reloaded.flat_parent_for_flat(1_999_999) == 19
    assert len(reloaded.parent_indices) == 2_000_000


@pytest.mark.parametrize("backend", ["pandas", *(["polars"] if has_polars else [])])
def test_fix11_distinct_csr_layouts_same_axis_spelling(tmp_path: Path, backend: str) -> None:
    @pipefunc(output_name="a", mapspec="x[i] -> a[i, j*]")
    def prod_a(x: int) -> list[int]:
        return [x] * x

    @pipefunc(output_name="b", mapspec="x[i] -> b[i, j*]")
    def prod_b(x: int) -> list[int]:
        return [x] * (3 - x)

    pipeline = Pipeline([prod_a, prod_b])

    # Case 1: different totals (1 vs 2) -> must NOT raise alignment error
    rf1 = tmp_path / "run_single"
    res1 = pipeline.map({"x": [1]}, run_folder=rf1, parallel=False, storage="file_array")
    for ds in (res1.to_xarray(), load_xarray_dataset(run_folder=rf1)):
        assert ds["a"].dims == ("i:j*",)
        assert ds["b"].dims == ("i:j*#2",)
        assert ds.sizes["i:j*"] == 1
        assert ds.sizes["i:j*#2"] == 2
        assert "x:j" in ds.coords
        assert "x:j#2" in ds.coords
        assert ds["a"].to_numpy().tolist() == [1]
        assert ds["b"].to_numpy().tolist() == [1, 1]

    for df in (
        res1.to_dataframe(backend=backend),
        load_dataframe(run_folder=rf1, backend=backend),
    ):
        assert len(df) == 2
        if backend == "pandas":
            rows = list(
                zip(df["x"], df["j"], df["a"], df["j#2"], df["b"]),
            )
        else:
            rows = list(
                zip(
                    df["x"].to_list(),
                    df["j"].to_list(),
                    df["a"].to_list(),
                    df["j#2"].to_list(),
                    df["b"].to_list(),
                ),
            )
        assert sorted(rows) == [(1, 0, 1, 0, 1), (1, 0, 1, 1, 1)]

    # Case 2: equal totals (3 vs 3), different offsets ([0, 1, 3] vs [0, 2, 3])
    # Must NOT pair elements from different parents by flat slot!
    rf2 = tmp_path / "run_equal_total"
    res2 = pipeline.map({"x": [1, 2]}, run_folder=rf2, parallel=False, storage="file_array")
    for ds in (res2.to_xarray(), load_xarray_dataset(run_folder=rf2)):
        assert ds["a"].dims == ("i:j*",)
        assert ds["b"].dims == ("i:j*#2",)
        assert ds.sizes["i:j*"] == 3
        assert ds.sizes["i:j*#2"] == 3
        assert ds["a"].to_numpy().tolist() == [1, 2, 2]
        assert ds["b"].to_numpy().tolist() == [1, 1, 2]

    for df in (
        res2.to_dataframe(backend=backend),
        load_dataframe(run_folder=rf2, backend=backend),
    ):
        # 1*2 + 2*1 = 4 exact relational rows on shared parent i
        assert len(df) == 4
        if backend == "pandas":
            rows = list(zip(df["x"], df["j"], df["a"], df["j#2"], df["b"]))
        else:
            rows = list(
                zip(
                    df["x"].to_list(),
                    df["j"].to_list(),
                    df["a"].to_list(),
                    df["j#2"].to_list(),
                    df["b"].to_list(),
                ),
            )
        assert sorted(rows) == [
            (1, 0, 1, 0, 1),
            (1, 0, 1, 1, 1),
            (2, 0, 2, 0, 2),
            (2, 1, 2, 0, 2),
        ]
        # Every row must match parent x for BOTH a and b
        assert all(x == a == b for x, _, a, _, b in rows)


@pytest.mark.parametrize("backend", ["pandas", *(["polars"] if has_polars else [])])
def test_fix11_distinct_csr_layouts_empty_parent_and_consumers(backend: str) -> None:
    @pipefunc(output_name="a", mapspec="x[i] -> a[i, j*]")
    def prod_a(x: int) -> list[int]:
        return [x] * x

    @pipefunc(output_name="b", mapspec="x[i] -> b[i, j*]")
    def prod_b(x: int) -> list[int]:
        return [x] * (3 - x)

    pipeline = Pipeline([prod_a, prod_b])
    # One producer has an empty row for parent 0 while the other has 3 rows
    res3 = pipeline.map({"x": [0, 2]}, parallel=False, storage="dict")
    df3 = res3.to_dataframe(backend=backend)
    # parent 0: 0 rows in a, 3 rows in b -> outer join gives 3 rows with a=null, x=0, b=0
    # parent 1: 2 rows in a, 1 row in b -> 2 rows with a=2, x=2, b=2
    assert len(df3) == 5
    if backend == "pandas":
        p0 = df3[df3["x"] == 0]
        assert len(p0) == 3
        assert p0["a"].isna().all()
        assert p0["b"].tolist() == [0, 0, 0]
        p1 = df3[df3["x"] == 2]
        assert len(p1) == 2
        assert p1["a"].tolist() == [2.0, 2.0]
        assert p1["b"].tolist() == [2, 2]
    else:
        import polars as pl

        p0 = df3.filter(pl.col("x") == 0)
        assert len(p0) == 3
        assert all(v is None or np.isnan(v) for v in p0["a"].to_list())
        assert p0["b"].to_list() == [0, 0, 0]
        p1 = df3.filter(pl.col("x") == 2)
        assert len(p1) == 2
        assert p1["a"].to_list() == [2.0, 2.0]
        assert p1["b"].to_list() == [2, 2]

    # Case 4: downstream consumers on each distinct layout share ONLY their own domain
    @pipefunc(output_name="a2", mapspec="a[i, j*] -> a2[i, j*]")
    def inc_a(a: int) -> int:
        return a + 10

    @pipefunc(output_name="b2", mapspec="b[i, j*] -> b2[i, j*]")
    def inc_b(b: int) -> int:
        return b + 100

    p_cons = Pipeline([prod_a, inc_a, prod_b, inc_b])
    res_c = p_cons.map({"x": [1, 2]}, parallel=False, storage="dict")
    ds_c = res_c.to_xarray()
    assert ds_c["a"].dims == ds_c["a2"].dims == ("i:j*",)
    assert ds_c["b"].dims == ds_c["b2"].dims == ("i:j*#2",)
    df_c = res_c.to_dataframe(backend=backend)
    assert len(df_c) == 4
    cols_c = [
        df_c[k].tolist() if backend == "pandas" else df_c[k].to_list()
        for k in ("x", "a", "a2", "b", "b2")
    ]
    assert sorted(zip(*cols_c)) == [
        (1, 1, 11, 1, 101),
        (1, 1, 11, 1, 101),
        (2, 2, 12, 2, 102),
        (2, 2, 12, 2, 102),
    ]


@pytest.mark.parametrize("backend", ["pandas", *(["polars"] if has_polars else [])])
def test_fix12_output_named_j_and_collision_with_j_idx(backend: str) -> None:
    @pipefunc(output_name="j", mapspec="x[i] -> j[i, j*]")
    def make_j(x: int) -> list[int]:
        return [x * 10 + k for k in range(x)]

    @pipefunc(output_name="count", mapspec="j[i, :] -> count[i]")
    def count_j(j: np.ndarray) -> int:
        return len(j)

    pipeline = Pipeline([make_j, count_j])
    res = pipeline.map({"x": [1, 2]}, parallel=False, storage="dict")
    ds = res.to_xarray()
    assert ds["j"].to_numpy().tolist() == [10, 20, 21]

    df = res.to_dataframe(backend=backend)
    assert "j" in df.columns
    assert "j_idx" in df.columns
    if backend == "pandas":
        assert df["j"].tolist() == [10, 20, 21]
        assert df["j_idx"].tolist() == [0, 0, 1]
        assert df["x"].tolist() == [1, 2, 2]
        assert df["count"].tolist() == [1, 2, 2]
    else:
        assert df["j"].to_list() == [10, 20, 21]
        assert df["j_idx"].to_list() == [0, 0, 1]
        assert df["x"].to_list() == [1, 2, 2]
        assert df["count"].to_list() == [1, 2, 2]

    # Also test when BOTH `j` and `j_idx` are real outputs -> ragged level gets `j_idx_2`
    @pipefunc(output_name="j_idx", mapspec="j[i, j*] -> j_idx[i, j*]")
    def make_j_idx(j: int) -> int:
        return j + 100

    p2 = Pipeline([make_j, make_j_idx])
    df2 = p2.map({"x": [1, 2]}, parallel=False, storage="dict").to_dataframe(backend=backend)
    assert {"x", "j", "j_idx", "j_idx_2"} <= set(df2.columns)
    vals_j = df2["j"].tolist() if backend == "pandas" else df2["j"].to_list()
    vals_j_idx = df2["j_idx"].tolist() if backend == "pandas" else df2["j_idx"].to_list()
    vals_lvl = df2["j_idx_2"].tolist() if backend == "pandas" else df2["j_idx_2"].to_list()
    assert vals_j == [10, 20, 21]
    assert vals_j_idx == [110, 120, 121]
    assert vals_lvl == [0, 0, 1]


@pytest.mark.parametrize("backend", ["pandas", *(["polars"] if has_polars else [])])
def test_fix12_output_named_internal_pos_prefix_survives(backend: str) -> None:
    @pipefunc(output_name="rows", mapspec="x[i] -> rows[i, j*]")
    def make_rows(x: int) -> list[int]:
        return [x * 10 + k for k in range(x)]

    @pipefunc(output_name="__pipefunc_pos__i", mapspec="x[i] -> __pipefunc_pos__i[i]")
    def make_pos_i(x: int) -> int:
        return x * 100

    @pipefunc(output_name="__pf_pos_i__", mapspec="rows[i, j*] -> __pf_pos_i__[i, j*]")
    def make_pf_pos_i(rows: int) -> int:
        return rows + 1

    pipeline = Pipeline([make_rows, make_pos_i, make_pf_pos_i])
    res = pipeline.map({"x": [0, 2]}, parallel=False, storage="dict")
    df = res.to_dataframe(backend=backend)
    assert "__pipefunc_pos__i" in df.columns
    assert "__pf_pos_i__" in df.columns
    if backend == "pandas":
        assert df["x"].tolist() == [0, 2, 2]
        assert df["__pipefunc_pos__i"].tolist() == [0, 200, 200]
        assert np.isnan(df["__pf_pos_i__"].iloc[0])
        assert df["__pf_pos_i__"].iloc[1:].tolist() == [21.0, 22.0]
    else:
        assert df["x"].to_list() == [0, 2, 2]
        assert df["__pipefunc_pos__i"].to_list() == [0, 200, 200]
        v0 = df["__pf_pos_i__"][0]
        assert v0 is None or np.isnan(v0)
        assert df["__pf_pos_i__"].to_list()[1:] == [21.0, 22.0]


@pytest.mark.parametrize("backend", ["pandas", *(["polars"] if has_polars else [])])
@pytest.mark.parametrize(
    ("mode", "expected_rows"),
    [
        ("nan_empty", [(1.75, 1, 10.0), (float("nan"), 0, float("nan"))]),
        (
            "first_empty",
            [(1.75, 0, float("nan")), (float("nan"), 2, 20.0), (float("nan"), 2, 30.0)],
        ),
        ("both_nonempty", [(1.75, 1, 10.0), (float("nan"), 2, 20.0), (float("nan"), 2, 30.0)]),
    ],
)
def test_fix12_fractional_and_nan_parent_coords_preserved(
    backend: str,
    mode: str,
    expected_rows: list[tuple[float, int, float]],
) -> None:
    @pipefunc(output_name="rows", mapspec="x[x] -> rows[x, j*]")
    def make_rows(x: float) -> list[int]:
        if mode == "nan_empty":
            return [] if np.isnan(x) else [10]
        if mode == "first_empty":
            return [20, 30] if np.isnan(x) else []
        return [20, 30] if np.isnan(x) else [10]

    @pipefunc(output_name="count", mapspec="rows[x, :] -> count[x]")
    def count_rows(rows: np.ndarray) -> int:
        return len(rows)

    pipeline = Pipeline([make_rows, count_rows])
    res = pipeline.map({"x": [1.75, float("nan")]}, parallel=False, storage="dict")
    df = res.to_dataframe(backend=backend)

    assert len(df) == len(expected_rows)
    if backend == "pandas":
        assert pd.api.types.is_float_dtype(df["x"].dtype)
        actual = list(zip(df["x"].tolist(), df["count"].tolist(), df["rows"].tolist()))
    else:
        import polars as pl

        assert df["x"].dtype == pl.Float64
        actual = list(zip(df["x"].to_list(), df["count"].to_list(), df["rows"].to_list()))

    for (ax, ac, ar), (ex, ec, er) in zip(actual, expected_rows):
        if np.isnan(ex):
            assert np.isnan(ax) if backend == "pandas" else (ax is None or np.isnan(ax))
        else:
            assert ax == ex
        assert ac == ec
        if np.isnan(er):
            assert np.isnan(ar) if backend == "pandas" else (ar is None or np.isnan(ar))
        else:
            assert ar == er

    if mode == "nan_empty":
        # Also test with string ragged values (triggers Polars fallback when PyArrow is absent)
        @pipefunc(output_name="tags", mapspec="x[x] -> tags[x, j*]")
        def make_tags(x: float) -> list[str]:
            return [] if np.isnan(x) else ["ok"]

        @pipefunc(output_name="n_tags", mapspec="tags[x, :] -> n_tags[x]")
        def count_tags(tags: np.ndarray) -> int:
            return len(tags)

        df_str = (
            Pipeline([make_tags, count_tags])
            .map(
                {"x": [1.75, float("nan")]},
                parallel=False,
                storage="dict",
            )
            .to_dataframe(backend=backend)
        )
        xs = df_str["x"].tolist() if backend == "pandas" else df_str["x"].to_list()
        tags_out = df_str["tags"].tolist() if backend == "pandas" else df_str["tags"].to_list()
        assert xs[0] == 1.75
        assert np.isnan(xs[1]) if backend == "pandas" else (xs[1] is None or np.isnan(xs[1]))
        assert tags_out[0] == "ok"
        assert pd.isna(tags_out[1]) if backend == "pandas" else tags_out[1] is None


@pytest.mark.skipif(not has_polars, reason="polars not installed")
def test_fix13_polars_without_pyarrow_preserves_dict_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import polars as pl

    def _no_pyarrow(_df: Any) -> Any:
        msg = "pyarrow is required"
        raise ImportError(msg)

    monkeypatch.setattr(pl, "from_pandas", _no_pyarrow)

    # 1. Regular mapped output returning dicts -> MUST stay pl.Object, NOT coerced to Struct
    @pipefunc(output_name="d", mapspec="x[i] -> d[i]")
    def make_dict(x: int) -> dict[str, int]:
        return {"a": 1} if x == 0 else {"b": 2}

    p_reg = Pipeline([make_dict])
    df_reg = p_reg.map({"x": [0, 1]}, parallel=False, storage="dict").to_dataframe(backend="polars")
    assert df_reg["d"].dtype == pl.Object
    assert df_reg["d"].to_list() == [{"a": 1}, {"b": 2}]

    # 2. Ragged outer-joined output returning dicts with an empty row -> stays pl.Object, None for empty
    @pipefunc(output_name="rows", mapspec="x[i] -> rows[i, j*]")
    def make_ragged_dicts(x: int) -> list[dict[str, int]]:
        if x == 0:
            return [{"a": 1}]
        if x == 1:
            return []
        return [{"b": 2}]

    @pipefunc(output_name="cnt", mapspec="rows[i, :] -> cnt[i]")
    def count_rows(rows: np.ndarray) -> int:
        return len(rows)

    p_rag = Pipeline([make_ragged_dicts, count_rows])
    df_rag = p_rag.map({"x": [0, 1, 2]}, parallel=False, storage="dict").to_dataframe(
        backend="polars",
    )
    assert df_rag["rows"].dtype == pl.Object
    assert df_rag["rows"].to_list() == [{"a": 1}, None, {"b": 2}]
    assert df_rag["cnt"].to_list() == [1, 0, 1]


def test_arch4_load_xarray_dataset_loads_run_info_and_store_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = _make_basic_pipeline()
    pipeline.map(
        {"doc": ["hello world", "", "single"]},
        run_folder=tmp_path,
        parallel=False,
        storage="file_array",
    )
    load_calls = 0
    store_calls = 0
    orig_load = RunInfo.load
    orig_init_store = RunInfo.init_store

    def _counting_load(cls: type[RunInfo], run_folder: str | Path) -> RunInfo:
        nonlocal load_calls
        load_calls += 1
        return orig_load.__func__(cls, run_folder)  # type: ignore[attr-defined]

    def _counting_init_store(self: RunInfo) -> Any:
        nonlocal store_calls
        store_calls += 1
        return orig_init_store(self)

    monkeypatch.setattr(RunInfo, "load", classmethod(_counting_load))
    monkeypatch.setattr(RunInfo, "init_store", _counting_init_store)

    ds = load_xarray_dataset(run_folder=tmp_path)
    assert set(ds.data_vars) == {"chunks", "emb", "summary"}
    assert load_calls == 1
    assert store_calls == 1


# ---------------------------------------------------------------------------
# Stage 1 Round 2 review regressions & targeted simplification tests
# ---------------------------------------------------------------------------


def test_r2_finding1_resume_disk_producer_narrowed_fixed_indices_reuses_layout(
    tmp_path: Path,
) -> None:
    """Positive 1: disk-backed producer + downstream file_array with narrowed fixed_indices."""
    chunk_calls = 0
    double_calls = 0

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def make_chunks(x: int) -> list[int]:
        nonlocal chunk_calls
        chunk_calls += 1
        return [x] * x

    @pipefunc(output_name="doubled", mapspec="chunks[i, j*] -> doubled[i, j*]")
    def double(chunks: int) -> int:
        nonlocal double_calls
        double_calls += 1
        return 2 * chunks

    pipeline = Pipeline([make_chunks, double])
    res1 = pipeline.map(
        {"x": [1, 2]},
        run_folder=tmp_path,
        storage="file_array",
        parallel=False,
    )
    assert res1["doubled"].output.to_list() == [[2], [4, 4]]
    assert chunk_calls == 2
    assert double_calls == 3

    # Narrowed resume on disk-backed producer: already_complete=True, reuses [0, 1, 3]
    res2 = pipeline.map(
        {"x": [1, 2]},
        run_folder=tmp_path,
        storage="file_array",
        resume=True,
        fixed_indices={"i": 1},
        parallel=False,
    )
    assert chunk_calls == 2  # Not recomputed
    assert double_calls == 3  # Reused from disk
    assert res2["chunks"].output.layout.offsets.tolist() == [0, 1, 3]
    assert res2["doubled"].output.layout.offsets.tolist() == [0, 1, 3]
    assert res2["doubled"].output[1].tolist() == [4, 4]
    assert load_outputs("doubled", run_folder=tmp_path).to_list() == [[2], [4, 4]]


def test_r2_finding1_resume_in_memory_producer_full_deterministic_reuses_downstream(
    tmp_path: Path,
) -> None:
    """Positive 2: in-memory producer (persist_memory=False) + file_array full resume."""
    chunk_calls = 0
    double_calls = 0

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def make_chunks(x: int) -> list[int]:
        nonlocal chunk_calls
        chunk_calls += 1
        return [x] * x

    @pipefunc(output_name="doubled", mapspec="chunks[i, j*] -> doubled[i, j*]")
    def double(chunks: int) -> int:
        nonlocal double_calls
        double_calls += 1
        return 2 * chunks

    pipeline = Pipeline([make_chunks, double])
    storage = {"chunks": "dict", "doubled": "file_array"}
    res1 = pipeline.map(
        {"x": [1, 2]},
        run_folder=tmp_path,
        storage=storage,
        persist_memory=False,
        parallel=False,
    )
    assert res1["doubled"].output.to_list() == [[2], [4, 4]]
    assert double_calls == 3

    res2 = pipeline.map(
        {"x": [1, 2]},
        run_folder=tmp_path,
        storage=storage,
        persist_memory=False,
        resume=True,
        parallel=False,
    )
    assert chunk_calls == 4  # In-memory producer recomputed deterministically
    assert double_calls == 3  # Persisted downstream file_array cleanly reused!
    assert res2["doubled"].output.to_list() == [[2], [4, 4]]


def test_r2_finding1_resume_in_memory_producer_narrowed_fixed_indices_fails_without_corruption(
    tmp_path: Path,
) -> None:
    """Negative 1: unpersisted dict producer + persisted file_array + narrowed fixed_indices."""
    chunk_calls = 0

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def make_chunks(x: int) -> list[int]:
        nonlocal chunk_calls
        chunk_calls += 1
        return [x] * x

    @pipefunc(output_name="doubled", mapspec="chunks[i, j*] -> doubled[i, j*]")
    def double(chunks: int) -> int:
        return 2 * chunks

    pipeline = Pipeline([make_chunks, double])
    storage = {"chunks": "dict", "doubled": "file_array"}
    res1 = pipeline.map(
        {"x": [1, 2]},
        run_folder=tmp_path,
        storage=storage,
        persist_memory=False,
        parallel=False,
    )
    assert res1["doubled"].output.to_list() == [[2], [4, 4]]
    assert chunk_calls == 2

    with pytest.raises(ValueError, match="CSR offsets"):
        pipeline.map(
            {"x": [1, 2]},
            run_folder=tmp_path,
            storage=storage,
            persist_memory=False,
            resume=True,
            fixed_indices={"i": 1},
            parallel=False,
        )

    # Failed fast BEFORE executing the producer!
    assert chunk_calls == 2
    # Persisted run_info and doubled file_array remain completely uncorrupted!
    assert RunInfo.load(tmp_path).ragged_layouts["chunks"].offsets.tolist() == [0, 1, 3]
    assert load_outputs("doubled", run_folder=tmp_path).to_list() == [[2], [4, 4]]


def test_r2_finding1_resume_in_memory_producer_zero_length_omitted_parent_allowed(
    tmp_path: Path,
) -> None:
    """Omitting a 0-length parent during in-memory producer resume does not shift offsets."""

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def make_chunks(x: int) -> list[int]:
        return [x] * x

    @pipefunc(output_name="doubled", mapspec="chunks[i, j*] -> doubled[i, j*]")
    def double(chunks: int) -> int:
        return 2 * chunks

    pipeline = Pipeline([make_chunks, double])
    storage = {"chunks": "dict", "doubled": "file_array"}
    res1 = pipeline.map(
        {"x": [0, 2]},
        run_folder=tmp_path,
        storage=storage,
        persist_memory=False,
        parallel=False,
    )
    assert res1["doubled"].output.to_list() == [[], [4, 4]]

    res2 = pipeline.map(
        {"x": [0, 2]},
        run_folder=tmp_path,
        storage=storage,
        persist_memory=False,
        resume=True,
        fixed_indices={"i": 1},
        parallel=False,
    )
    assert res2["doubled"].output.layout.offsets.tolist() == [0, 0, 2]
    assert res2["doubled"].output[1].tolist() == [4, 4]
    assert load_outputs("doubled", run_folder=tmp_path).to_list() == [[], [4, 4]]


def test_r2_finding1_resume_nondeterministic_producer_fails_without_corruption(
    tmp_path: Path,
) -> None:
    """Negative 2: non-deterministic in-memory producer changing row lengths on resume."""
    mode = {"run": 1}

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def make_chunks(x: int) -> list[int]:
        n = x if mode["run"] == 1 else (3 - x)
        return [x] * n

    @pipefunc(output_name="doubled", mapspec="chunks[i, j*] -> doubled[i, j*]")
    def double(chunks: int) -> int:
        return 2 * chunks

    pipeline = Pipeline([make_chunks, double])
    storage = {"chunks": "dict", "doubled": "file_array"}
    res1 = pipeline.map(
        {"x": [1, 2]},
        run_folder=tmp_path,
        storage=storage,
        persist_memory=False,
        parallel=False,
    )
    assert res1["doubled"].output.to_list() == [[2], [4, 4]]

    mode["run"] = 2
    with pytest.raises(ValueError, match="does not match persisted layout"):
        pipeline.map(
            {"x": [1, 2]},
            run_folder=tmp_path,
            storage=storage,
            persist_memory=False,
            resume=True,
            parallel=False,
        )

    # Persisted run_info and doubled remain completely intact!
    assert RunInfo.load(tmp_path).ragged_layouts["chunks"].offsets.tolist() == [0, 1, 3]
    assert load_outputs("doubled", run_folder=tmp_path).to_list() == [[2], [4, 4]]


@pytest.mark.parametrize("storage", ["file_array", "dict", "zarr_file_array"])
def test_r2_finding2_unresolved_dynamic_internal_shape_empty_broadcast_and_reducer(
    tmp_path: Path,
    storage: str,
) -> None:
    """Empty broadcast dim + internal_shape='?': map(), load_outputs(), load_all_outputs(), reducer."""
    if storage == "zarr_file_array" and not has_zarr:
        pytest.skip("zarr not installed")

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def make_chunks(x: int) -> list[int]:
        return [x] * x

    @pipefunc(
        output_name="out",
        mapspec="chunks[i, j*], v[k] -> out[k, i, j*, p]",
        internal_shape="?",
    )
    def expand(chunks: int, v: int) -> np.ndarray:
        return np.array([chunks + v, chunks - v])

    @pipefunc(output_name="summary", mapspec="out[:, i, :, :] -> summary[i]")
    def summarize(out: np.ndarray) -> tuple[int, ...]:
        return out.shape

    pipeline = Pipeline([make_chunks, expand, summarize])
    res = pipeline.map(
        {"x": [1, 2], "v": []},
        run_folder=tmp_path,
        storage=storage,
        persist_memory=(storage == "dict"),
        parallel=False,
    )
    assert res["out"].output.shape == (0, 2, None, 0)
    assert res["summary"].output.tolist() == [(0, 1, 0), (0, 2, 0)]
    assert RunInfo.load(tmp_path).resolved_shapes["out"] == (3, 0, "?")

    loaded_out = load_outputs("out", run_folder=tmp_path)
    assert isinstance(loaded_out, RaggedArray)
    assert loaded_out.shape == (0, 2, None, 0)

    loaded_all = load_all_outputs(tmp_path)
    assert loaded_all["out"].shape == (0, 2, None, 0)
    assert loaded_all["summary"].tolist() == [(0, 1, 0), (0, 2, 0)]


@pytest.mark.parametrize("storage", ["file_array", "dict", "zarr_file_array"])
def test_r2_finding2_unresolved_dynamic_internal_shape_empty_fixed_slice_then_resume(
    tmp_path: Path,
    storage: str,
) -> None:
    """Nonempty v + fixed_indices={'k': slice(0, 0)} + internal_shape='?', then resume real work."""
    if storage == "zarr_file_array" and not has_zarr:
        pytest.skip("zarr not installed")

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def make_chunks(x: int) -> list[int]:
        return [x] * x

    @pipefunc(
        output_name="out",
        mapspec="chunks[i, j*], v[k] -> out[k, i, j*, p]",
        internal_shape="?",
    )
    def expand(chunks: int, v: int) -> np.ndarray:
        return np.array([chunks + v, chunks - v])

    pipeline = Pipeline([make_chunks, expand])
    inputs = {"x": [1, 2], "v": [10, 20]}
    res1 = pipeline.map(
        inputs,
        run_folder=tmp_path,
        storage=storage,
        persist_memory=(storage == "dict"),
        fixed_indices={"k": slice(0, 0)},
        parallel=False,
    )
    assert res1["out"].output.shape == (2, 2, None, 0)
    assert RunInfo.load(tmp_path).resolved_shapes["out"] == (3, 2, "?")

    loaded1 = load_outputs("out", run_folder=tmp_path)
    assert loaded1.shape == (2, 2, None, 0)
    assert load_all_outputs(tmp_path)["out"].shape == (2, 2, None, 0)

    # Now resume with real work -> resolves width=2 cleanly!
    res2 = pipeline.map(
        inputs,
        run_folder=tmp_path,
        storage=storage,
        persist_memory=(storage == "dict"),
        resume=True,
        parallel=False,
    )
    assert res2["out"].output.shape == (2, 2, None, 2)
    assert RunInfo.load(tmp_path).resolved_shapes["out"] == (3, 2, 2)
    loaded2 = load_outputs("out", run_folder=tmp_path)
    assert loaded2.shape == (2, 2, None, 2)
    assert loaded2[0, 0].tolist() == [[11, -9]]
    assert loaded2[1, 1].tolist() == [[22, -18], [22, -18]]


@pytest.mark.parametrize("storage", ["file_array", "dict", "zarr_file_array"])
def test_r2_finding3_all_error_dynamic_internal_shape_defers_and_resolves_on_resume(
    tmp_path: Path,
    storage: str,
) -> None:
    """Single-step all-error '?' resolves cleanly on resume; persisted downstream errors reject resume."""
    if storage == "zarr_file_array" and not has_zarr:
        pytest.skip("zarr not installed")

    calls: list[tuple[int, int]] = []

    @pipefunc(
        output_name="out",
        mapspec="chunks[i, j*], k[k] -> out[i, j*, k, p]",
        internal_shape="?",
    )
    def compute(chunks: int, k: int) -> np.ndarray:
        calls.append((chunks, k))
        if k == 0:
            msg = f"fail at k=0 for {chunks}"
            raise ValueError(msg)
        return np.array([chunks, chunks + 1])

    @pipefunc(output_name="summary", mapspec="out[i, :, k, :] -> summary[i, k]")
    def summarize(out: np.ndarray) -> int:
        return int(np.sum(out))

    inputs = {"chunks": RaggedArray.from_lists([[1], [2, 3]]), "k": [0, 1]}
    map_kw: dict[str, Any] = {
        "storage": storage,
        "persist_memory": (storage == "dict"),
        "error_handling": "continue",
        "parallel": False,
    }

    # Part A: single-step compute (no persisted downstream PropagatedErrorSnapshot) resumes cleanly
    single_dir = tmp_path / "single"
    pipe_single = Pipeline([compute])
    res1 = pipe_single.map(inputs, run_folder=single_dir, fixed_indices={"k": 0}, **map_kw)
    assert res1["out"].output.contains_error
    assert RunInfo.load(single_dir).resolved_shapes["out"] == (3, 2, "?")
    assert not (single_dir / "_ragged_pending_errors").exists()
    loaded1 = load_outputs("out", run_folder=single_dir)
    assert isinstance(loaded1, RaggedArray)
    assert loaded1.shape == (2, None, 2, 0)
    assert isinstance(loaded1.flat_data, np.ma.MaskedArray)
    assert loaded1.flat_data.size == 0
    if storage != "dict":
        disk_status = status_from_run_folder(single_dir)
        assert disk_status["outputs"]["out"]["progress"] == 0.0
        assert disk_status["outputs"]["out"]["complete"] is False

    # Run 2: resume with k=1 -> resolves true width=2 cleanly!
    calls.clear()
    res2 = pipe_single.map(
        inputs,
        run_folder=single_dir,
        resume=True,
        fixed_indices={"k": 1},
        **map_kw,
    )
    assert len(calls) == 3
    assert res2["out"].output.shape == (2, None, 2, 2)
    assert res2["out"].output[0, :, 1].tolist() == [[1, 2]]
    assert res2["out"].output[1, :, 1].tolist() == [[2, 3], [3, 4]]
    assert RunInfo.load(single_dir).resolved_shapes["out"] == (3, 2, 2)

    # Run 3: full resume re-runs ONLY the missing k=0 slice into the resolved width=2 storage
    calls.clear()
    res3 = pipe_single.map(inputs, run_folder=single_dir, resume=True, **map_kw)
    assert calls == [(1, 0), (2, 0), (3, 0)]
    assert res3["out"].output.shape == (2, None, 2, 2)
    loaded3 = load_outputs("out", run_folder=single_dir)
    assert loaded3.shape == (2, None, 2, 2)
    assert loaded3[0, :, 1].tolist() == [[1, 2]]
    assert loaded3[1, :, 1].tolist() == [[2, 3], [3, 4]]
    assert all(
        isinstance(loaded3[pi, j, 0, p_idx], ErrorSnapshot)
        for pi, rlen in enumerate((1, 2))
        for j in range(rlen)
        for p_idx in range(2)
    )

    # Part B: with downstream summarize persisting PropagatedErrorSnapshot, resume=True raises ValueError
    down_dir = tmp_path / "downstream"
    pipe_down = Pipeline([compute, summarize])
    res_d1 = pipe_down.map(inputs, run_folder=down_dir, fixed_indices={"k": 0}, **map_kw)
    assert all(
        isinstance(res_d1["summary"].output[i, 0], PropagatedErrorSnapshot) for i in range(2)
    )
    with pytest.raises(ValueError, match="unresolved dynamic shape"):
        pipe_down.map(inputs, run_folder=down_dir, resume=True, fixed_indices={"k": 1}, **map_kw)


@pytest.mark.parametrize("storage", ["file_array", "zarr_file_array"])
def test_r2_finding3_repeated_all_error_stays_unresolved_until_full_resume(
    tmp_path: Path,
    storage: str,
) -> None:
    """Repeated all-error runs stay pending/unresolved on disk; full resume resolves width=3."""
    if storage == "zarr_file_array" and not has_zarr:
        pytest.skip("zarr not installed")

    calls: list[int] = []

    @pipefunc(
        output_name="out",
        mapspec="chunks[i, j*], k[k] -> out[i, j*, k, p]",
        internal_shape="?",
    )
    def compute(chunks: int, k: int) -> np.ndarray:
        calls.append(k)
        if k < 2:
            msg = f"fail k={k}"
            raise ValueError(msg)
        return np.array([chunks, chunks + 1, chunks + 2])

    pipeline = Pipeline([compute])
    inputs = {"chunks": RaggedArray.from_lists([[1], [2, 3]]), "k": [0, 1, 2]}

    # Run 1: k=0 fails -> remains pending/0% on disk with no sidecar
    res1 = pipeline.map(
        inputs,
        run_folder=tmp_path,
        storage=storage,
        error_handling="continue",
        fixed_indices={"k": 0},
        parallel=False,
    )
    assert res1["out"].output.contains_error
    assert RunInfo.load(tmp_path).resolved_shapes["out"] == (3, 3, "?")
    assert not (tmp_path / "_ragged_pending_errors").exists()
    st1 = status_from_run_folder(tmp_path)
    assert st1["status"] == "pending"
    assert st1["outputs"]["out"]["progress"] == 0.0

    # Run 2: k=1 also fails -> still unresolved, empty masked RaggedArray on disk
    res2 = pipeline.map(
        inputs,
        run_folder=tmp_path,
        storage=storage,
        error_handling="continue",
        resume=True,
        fixed_indices={"k": 1},
        parallel=False,
    )
    assert res2["out"].output.contains_error
    assert RunInfo.load(tmp_path).resolved_shapes["out"] == (3, 3, "?")
    assert not (tmp_path / "_ragged_pending_errors").exists()
    loaded2 = load_outputs("out", run_folder=tmp_path)
    assert loaded2.shape == (2, None, 3, 0)
    assert isinstance(loaded2.flat_data, np.ma.MaskedArray)

    # Run 3: full resume executes all slices, resolves width=3, and stores k=0/k=1 errors at width=3
    calls.clear()
    res3 = pipeline.map(
        inputs,
        run_folder=tmp_path,
        storage=storage,
        error_handling="continue",
        resume=True,
        parallel=False,
    )
    assert sorted(calls) == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert res3["out"].output.shape == (2, None, 3, 3)
    assert res3["out"].output[0, :, 2].tolist() == [[1, 2, 3]]
    assert res3["out"].output[1, :, 2].tolist() == [[2, 3, 4], [3, 4, 5]]
    assert isinstance(res3["out"].output[0, 0, 0, 2], ErrorSnapshot)
    assert isinstance(res3["out"].output[1, 1, 1, 2], ErrorSnapshot)

    loaded = load_outputs("out", run_folder=tmp_path)
    assert loaded.shape == (2, None, 3, 3)
    assert loaded[1, :, 2].tolist() == [[2, 3, 4], [3, 4, 5]]
    assert isinstance(loaded[0, 0, 0, 0], ErrorSnapshot)
    assert isinstance(loaded[1, 0, 1, 2], ErrorSnapshot)


@pytest.mark.parametrize("cache_type", ["simple", "hybrid"])
def test_r2_finding4_cache_replayable_with_output_picker(
    cache_type: str,
) -> None:
    """Cache stores raw pre-picker outputs and replays cleanly with output_picker on hits."""
    calls = 0

    @pipefunc(
        output_name=("chunks", "count"),
        mapspec="x[i] -> chunks[i, j*], count[i]",
        cache=True,
        output_picker=lambda result, name: result[name],
    )
    def make_rows(x: int) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"chunks": list(range(x)), "count": x}

    pipeline = Pipeline([make_rows], cache_type=cache_type)  # type: ignore[arg-type]
    res = pipeline.map({"x": [2, 2]}, parallel=False, storage="dict")
    assert calls == 1
    assert res["chunks"].output.to_list() == [[0, 1], [0, 1]]
    assert res["count"].output.tolist() == [2, 2]

    # Second map call hits cache and must still return exact rows
    res2 = pipeline.map({"x": [2, 2]}, parallel=False, storage="dict")
    assert calls == 1
    assert res2["chunks"].output.to_list() == [[0, 1], [0, 1]]
    assert res2["count"].output.tolist() == [2, 2]


@pytest.mark.parametrize("cache_type", ["simple", "hybrid"])
def test_r2_finding4_invalid_ragged_row_does_not_pollute_cache(cache_type: str) -> None:
    """Validation failure on ragged output must NOT populate the cache."""
    attempt = {"n": 0}

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]", cache=True)
    def flaky(x: int) -> Any:
        attempt["n"] += 1
        if attempt["n"] == 1:
            return "not-a-list"  # Disallowed str row -> TypeError
        return [x, x + 1]

    pipeline = Pipeline([flaky], cache_type=cache_type)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must return a sequence"):
        pipeline.map({"x": [1]}, parallel=False, storage="dict")

    res = pipeline.map({"x": [1, 1]}, parallel=False, storage="dict")
    assert attempt["n"] == 2  # Re-ran once, then second element hit cache
    assert res["chunks"].output.to_list() == [[1, 2], [1, 2]]


def test_r2_finding5_dataframe_independent_same_named_axis_different_extents_regular_and_ragged() -> (
    None
):
    """Independent branches reusing axis 'i' with different extents cross-join without IndexError."""

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def make_chunks(x: int) -> list[int]:
        return [x * 10]

    @pipefunc(output_name="regular", mapspec="v[i] -> regular[i]")
    def make_regular(v: int) -> int:
        return v * 2

    p1 = Pipeline([make_chunks, make_regular])
    res1 = p1.map({"x": [1], "v": [5, 6]}, parallel=False, storage="dict")
    df1 = res1.to_dataframe(backend="pandas")
    assert len(df1) == 2
    assert df1["x"].tolist() == [1, 1]
    assert df1["chunks"].tolist() == [10, 10]
    assert df1["j"].tolist() == [0, 0]
    assert sorted(zip(df1["v"].tolist(), df1["regular"].tolist())) == [(5, 10), (6, 12)]

    if has_polars:
        pl1 = res1.to_dataframe(backend="polars")
        assert len(pl1) == 2
        assert pl1["x"].to_list() == [1, 1]
        assert sorted(zip(pl1["v"].to_list(), pl1["regular"].to_list())) == [(5, 10), (6, 12)]

    # Second repro: BOTH branches are ragged with same axis label 'i' and different parent extents
    @pipefunc(output_name="other", mapspec="v[i] -> other[i, j*]")
    def make_other(v: int) -> list[int]:
        return [v, v + 1]

    p2 = Pipeline([make_chunks, make_other])
    res2 = p2.map({"x": [1], "v": [5, 6]}, parallel=False, storage="dict")
    df2 = res2.to_dataframe(backend="pandas")
    assert len(df2) == 4  # 1 row in chunks x 4 rows in other
    assert df2["x"].tolist() == [1, 1, 1, 1]
    assert df2["chunks"].tolist() == [10, 10, 10, 10]
    assert sorted(zip(df2["v"].tolist(), df2["other"].tolist())) == [
        (5, 5),
        (5, 6),
        (6, 6),
        (6, 7),
    ]

    if has_polars:
        pl2 = res2.to_dataframe(backend="polars")
        assert len(pl2) == 4
        assert pl2["x"].to_list() == [1, 1, 1, 1]
        assert sorted(zip(pl2["v"].to_list(), pl2["other"].to_list())) == [
            (5, 5),
            (5, 6),
            (6, 6),
            (6, 7),
        ]


def test_r2_finding5_dataframe_same_named_axis_same_extent_preserves_outer_join() -> None:
    """Same axis label with SAME extent still outer-joins cleanly (preserving empty rows)."""

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def make_chunks(x: int) -> list[int]:
        return [x * 10] * x

    @pipefunc(output_name="regular", mapspec="v[i] -> regular[i]")
    def make_regular(v: int) -> int:
        return v * 2

    pipeline = Pipeline([make_chunks, make_regular])
    res = pipeline.map({"x": [0, 2], "v": [5, 6]}, parallel=False, storage="dict")
    df = res.to_dataframe(backend="pandas")
    # i=0 has 0 chunks (1 outer-joined row with NaN) + i=1 has 2 chunks = 3 rows total!
    assert len(df) == 3
    row_i0 = df[df["v"] == 5]
    assert len(row_i0) == 1
    assert row_i0["x"].iloc[0] == 0
    assert row_i0["regular"].iloc[0] == 10
    assert pd.isna(row_i0["chunks"].iloc[0])

    rows_i1 = df[df["v"] == 6]
    assert len(rows_i1) == 2
    assert rows_i1["x"].tolist() == [2, 2]
    assert rows_i1["chunks"].tolist() == [20, 20]
    assert rows_i1["regular"].tolist() == [12, 12]


def test_r2_finding5_dataframe_fallback_synthetic_coords_colliding_labels_different_sizes() -> None:
    """Two independent root RaggedArrays with colliding fallback label 'i' and different sizes."""

    @pipefunc(output_name="a_out", mapspec="a[i, j*] -> a_out[i, j*]")
    def double_a(a: int) -> int:
        return a * 2

    @pipefunc(output_name="b_out", mapspec="b[i, k*] -> b_out[i, k*]")
    def double_b(b: int) -> int:
        return b * 3

    pipeline = Pipeline([double_a, double_b])
    res = pipeline.map(
        {
            "a": RaggedArray.from_lists([[1]]),  # parent size 1 on 'i'
            "b": RaggedArray.from_lists([[10], [20, 30]]),  # parent size 2 on 'i'
        },
        parallel=False,
        storage="dict",
    )
    df = res.to_dataframe(backend="pandas")
    assert len(df) == 3  # 1 row from a_out x 3 rows from b_out
    assert "i" in df.columns
    assert "i_idx" in df.columns
    assert df["a_out"].tolist() == [2, 2, 2]
    assert sorted(df["b_out"].tolist()) == [30, 60, 90]

    if has_polars:
        pl_df = res.to_dataframe(backend="polars")
        assert len(pl_df) == 3
        assert "i" in pl_df.columns
        assert "i_idx" in pl_df.columns
        assert sorted(pl_df["b_out"].to_list()) == [30, 60, 90]


def test_r2_default_valued_root_ragged_array_xarray_and_dataframe_export(tmp_path: Path) -> None:
    """Default-valued root RaggedArrays export cleanly via to_xarray/to_dataframe/load_*."""
    default_chunks = RaggedArray.from_lists([[1, 2], [3]])

    @pipefunc(output_name="doubled", mapspec="chunks[i, j*] -> doubled[i, j*]")
    def double(chunks: int) -> int:
        return chunks * 2

    p1 = Pipeline([double])
    p1.update_defaults({"chunks": default_chunks})
    res1 = p1.map({}, run_folder=tmp_path / "run1", parallel=False, storage="file_array")
    ds1 = res1.to_xarray()
    assert "chunks" in ds1.coords
    assert "doubled" in ds1.data_vars
    df1 = res1.to_dataframe(backend="pandas")
    assert df1["chunks"].tolist() == [1, 2, 3]
    assert df1["doubled"].tolist() == [2, 4, 6]

    ds1_loaded = load_xarray_dataset(run_folder=tmp_path / "run1")
    assert "chunks" in ds1_loaded.coords
    df1_loaded = load_dataframe(run_folder=tmp_path / "run1", backend="pandas")
    assert df1_loaded["chunks"].tolist() == [1, 2, 3]
    assert df1_loaded["doubled"].tolist() == [2, 4, 6]

    # Reducer-only subpipeline with default root RaggedArray (no '*' in mapspec!)
    @pipefunc(output_name="sums", mapspec="chunks[i, :] -> sums[i]")
    def row_sum(chunks: np.ndarray) -> int:
        return int(sum(chunks))

    p2 = Pipeline([row_sum])
    p2.update_defaults({"chunks": default_chunks})
    res2 = p2.map({}, run_folder=tmp_path / "run2", parallel=False, storage="file_array")
    ds2 = res2.to_xarray()
    assert ds2["sums"].to_numpy().tolist() == [3, 3]
    df2 = res2.to_dataframe(backend="pandas")
    assert df2["sums"].tolist() == [3, 3]
    ds2_loaded = load_xarray_dataset(run_folder=tmp_path / "run2")
    assert ds2_loaded["sums"].to_numpy().tolist() == [3, 3]


@pytest.mark.parametrize("storage", ["file_array", "dict", "zarr_file_array"])
@pytest.mark.parametrize("return_results", [True, False])
def test_r2_finding3_all_error_downstream_full_reducer_and_non_mapspec(
    tmp_path: Path,
    storage: str,
    return_results: bool,
) -> None:
    """Full all-error run with '?' propagates in-run to reducers & non-mapspec; disk reload is empty."""
    if storage == "zarr_file_array" and not has_zarr:
        pytest.skip("zarr not installed")

    @pipefunc(
        output_name="out",
        mapspec="chunks[i, j*], k[k] -> out[i, j*, k, p]",
        internal_shape="?",
    )
    def always_fail(chunks: int, k: int) -> np.ndarray:
        msg = f"fail {chunks}, {k}"
        raise ValueError(msg)

    @pipefunc(output_name="summary", mapspec="out[i, :, :, :] -> summary[i]")
    def summarize(out: np.ndarray) -> int:
        return int(np.sum(out))

    @pipefunc(output_name="whole")
    def non_mapspec_reader(out: RaggedArray) -> int:
        return out.total

    pipeline = Pipeline([always_fail, summarize, non_mapspec_reader])
    res = pipeline.map(
        {"chunks": RaggedArray.from_lists([[1], [2, 3]]), "k": [0]},
        run_folder=tmp_path,
        storage=storage,
        persist_memory=(storage == "dict"),
        error_handling="continue",
        return_results=return_results,
        parallel=False,
    )
    if return_results:
        assert res["out"].output.contains_error
        assert all(isinstance(v, PropagatedErrorSnapshot) for v in res["summary"].output)
        assert isinstance(res["whole"].output, PropagatedErrorSnapshot)
    else:
        assert res == {}
    assert RunInfo.load(tmp_path).resolved_shapes["out"] == (3, 1, "?")
    assert not (tmp_path / "_ragged_pending_errors").exists()

    loaded = load_all_outputs(tmp_path)
    assert isinstance(loaded["out"], RaggedArray)
    assert loaded["out"].shape == (2, None, 1, 0)
    assert isinstance(loaded["out"].flat_data, np.ma.MaskedArray)
    assert loaded["out"].flat_data.size == 0
    assert all(isinstance(v, PropagatedErrorSnapshot) for v in loaded["summary"])
    assert isinstance(loaded["whole"], PropagatedErrorSnapshot)


@pytest.mark.parametrize("storage", ["file_array", "zarr_file_array"])
@pytest.mark.parametrize("executor_cls", [ThreadPoolExecutor, ProcessPoolExecutor])
def test_r2_finding3_parallel_return_results_false_all_error_then_resume(
    tmp_path: Path,
    storage: str,
    executor_cls: type[ThreadPoolExecutor | ProcessPoolExecutor],
) -> None:
    """Parallel + return_results=False resolves single-step on resume and rejects stale downstream resume."""
    if storage == "zarr_file_array" and not has_zarr:
        pytest.skip("zarr not installed")

    pipe_single = Pipeline([_r2_fail_at_k0_dynamic])
    pipe_down = Pipeline([_r2_fail_at_k0_dynamic, _r2_sum_dynamic_out])
    inputs = {"chunks": RaggedArray.from_lists([[1], [2, 3]]), "k": [0, 1]}
    single_dir = tmp_path / "single"
    down_dir = tmp_path / "downstream"

    with executor_cls(max_workers=2) as executor:
        # Part A: single-step unresolved '?' resolves cleanly on resume
        res1 = pipe_single.map(
            inputs,
            run_folder=single_dir,
            storage=storage,
            error_handling="continue",
            fixed_indices={"k": 0},
            parallel=True,
            executor=executor,
            return_results=False,
        )
        assert res1 == {}
        ri1 = RunInfo.load(single_dir)
        assert ri1.resolved_shapes["out"] == (3, 2, "?")
        assert not (single_dir / "_ragged_pending_errors").exists()
        st1 = status_from_run_folder(single_dir)
        assert st1["outputs"]["out"]["progress"] == 0.0
        assert st1["outputs"]["out"]["complete"] is False
        out1 = load_outputs("out", run_folder=single_dir)
        assert out1.shape == (2, None, 2, 0)
        assert isinstance(out1.flat_data, np.ma.MaskedArray)

        res2 = pipe_single.map(
            inputs,
            run_folder=single_dir,
            storage=storage,
            error_handling="continue",
            resume=True,
            fixed_indices={"k": 1},
            parallel=True,
            executor=executor,
            return_results=False,
        )
        assert res2 == {}

        # Full resume fills the remaining k=0 errors into the now-resolved width=2 storage
        res3 = pipe_single.map(
            inputs,
            run_folder=single_dir,
            storage=storage,
            error_handling="continue",
            resume=True,
            parallel=True,
            executor=executor,
            return_results=False,
        )
        assert res3 == {}

        # Part B: with downstream summary persisting PropagatedErrorSnapshot, resume=True raises ValueError
        res_d1 = pipe_down.map(
            inputs,
            run_folder=down_dir,
            storage=storage,
            error_handling="continue",
            fixed_indices={"k": 0},
            parallel=True,
            executor=executor,
            return_results=False,
        )
        assert res_d1 == {}
        out_d1, summary_d1 = load_outputs("out", "summary", run_folder=down_dir)
        assert out_d1.shape == (2, None, 2, 0)
        assert all(isinstance(summary_d1[i, 0], PropagatedErrorSnapshot) for i in range(2))
        with pytest.raises(ValueError, match="unresolved dynamic shape"):
            pipe_down.map(
                inputs,
                run_folder=down_dir,
                storage=storage,
                error_handling="continue",
                resume=True,
                fixed_indices={"k": 1},
                parallel=True,
                executor=executor,
                return_results=False,
            )

    ri3 = RunInfo.load(single_dir)
    assert ri3.resolved_shapes["out"] == (3, 2, 2)
    assert not (single_dir / "_ragged_pending_errors").exists()

    loaded = load_outputs("out", run_folder=single_dir)
    assert loaded.shape == (2, None, 2, 2)
    assert loaded[0, :, 1].tolist() == [[1, 2]]
    assert loaded[1, :, 1].tolist() == [[2, 3], [3, 4]]
    assert isinstance(loaded[0, 0, 0, 0], ErrorSnapshot)
    assert isinstance(loaded[1, 1, 0, 1], ErrorSnapshot)


def test_r2_finding5_polars_fallback_without_pyarrow(monkeypatch: pytest.MonkeyPatch) -> None:
    """Polars export falls back cleanly when pyarrow is unavailable (pl.from_pandas ImportError)."""
    if not has_polars:
        pytest.skip("polars not installed")
    import polars as pl

    def _raise_no_pyarrow(*args: Any, **kwargs: Any) -> Any:
        msg = "pyarrow is required for from_pandas"
        raise ImportError(msg)

    monkeypatch.setattr(pl, "from_pandas", _raise_no_pyarrow)

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def make_chunks(x: int) -> list[int]:
        return [x * 10] * x

    @pipefunc(output_name="regular", mapspec="v[i] -> regular[i]")
    def make_regular(v: int) -> int:
        return v * 2

    pipeline = Pipeline([make_chunks, make_regular])
    # Different extents -> cross join
    res_diff = pipeline.map({"x": [1], "v": [5, 6]}, parallel=False, storage="dict")
    pl_diff = res_diff.to_dataframe(backend="polars")
    assert len(pl_diff) == 2
    assert pl_diff["chunks"].to_list() == [10, 10]

    # Same extent with an empty ragged row -> outer join with nulls
    res_same = pipeline.map({"x": [0, 2], "v": [5, 6]}, parallel=False, storage="dict")
    pl_same = res_same.to_dataframe(backend="polars")
    assert len(pl_same) == 3
    assert pl_same.filter(pl.col("v") == 5)["chunks"].to_list() == [None]
    assert pl_same.filter(pl.col("v") == 6)["chunks"].to_list() == [20, 20]


def test_r2_type_validation_ragged_reducer_with_extra_axes_vs_whole_ragged() -> None:
    """Slicing only extra/internal+ragged axes yields ndarray; slicing parent+ragged yields RaggedArray."""

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def make_chunks(x: int) -> list[int]:
        return [x] * x

    @pipefunc(
        output_name="out",
        mapspec="chunks[i, j*], v[k] -> out[k, i, j*, p]",
        internal_shape="?",
    )
    def expand(chunks: int, v: int) -> np.ndarray:
        return np.array([chunks + v, chunks - v])

    @pipefunc(output_name="per_parent", mapspec="out[:, i, :, :] -> per_parent[i]")
    def reduce_per_parent(out: np.ndarray) -> tuple[int, ...]:
        return out.shape

    @pipefunc(output_name="whole_ok", mapspec="out[k, :, :, :] -> whole_ok[k]")
    def reduce_whole_ok(out: RaggedArray) -> int:
        return out.total

    @pipefunc(output_name="whole_bad", mapspec="out[k, :, :, :] -> whole_bad[k]")
    def reduce_whole_bad(out: np.ndarray) -> int:
        return int(out.size)

    @pipefunc(output_name="whole_none_ok")
    def consume_whole_ok(out: RaggedArray) -> int:
        return out.total

    @pipefunc(output_name="whole_none_bad")
    def consume_whole_bad(out: np.ndarray) -> int:
        return int(out.size)

    # Single-parent slice with sliced extra+internal axes -> ndarray (passes validation)
    Pipeline([make_chunks, expand, reduce_per_parent])
    # Multi-parent slice & non-mapspec -> RaggedArray (passes RaggedArray, rejects ndarray)
    Pipeline([make_chunks, expand, reduce_whole_ok])
    Pipeline([make_chunks, expand, consume_whole_ok])
    with pytest.raises(TypeError, match="Inconsistent type annotations"):
        Pipeline([make_chunks, expand, reduce_whole_bad])
    with pytest.raises(TypeError, match="Inconsistent type annotations"):
        Pipeline([make_chunks, expand, consume_whole_bad])


# ===========================================================================
# Round 3 / Call 4 Regression Tests (Decisions A & B)
# ===========================================================================


def test_r3_dict_persist_memory_unresolved_all_error_and_downstream_abort_then_resume(
    tmp_path: Path,
) -> None:
    """storage='dict' + persist_memory=True stays clean across unresolved '?' + downstream abort."""

    class _SimulatedAbort(BaseException):
        pass

    abort_downstream = {"abort": False}

    @pipefunc(
        output_name="out",
        mapspec="chunks[i, j*], k[k] -> out[i, j*, k, p]",
        internal_shape="?",
    )
    def compute(chunks: int, k: int) -> np.ndarray:
        if k == 0:
            msg = f"fail at k=0 for {chunks}"
            raise ValueError(msg)
        return np.array([chunks, chunks + 10])

    @pipefunc(output_name="final", mapspec="out[i, :, k, :] -> final[i, k]")
    def finish(out: np.ndarray) -> int:
        return int(np.sum(out))

    # Part 1a: single-step error_handling='continue' with persist_memory=True resolves on resume
    inputs = {"chunks": RaggedArray.from_lists([[1], [2, 3]]), "k": [0, 1]}
    pipe_single = Pipeline([compute])
    res1 = pipe_single.map(
        inputs,
        run_folder=tmp_path / "cont_single",
        storage="dict",
        persist_memory=True,
        error_handling="continue",
        fixed_indices={"k": 0},
        parallel=False,
    )
    assert res1["out"].output.contains_error
    assert not (tmp_path / "cont_single" / "_ragged_pending_errors").exists()
    assert RunInfo.load(tmp_path / "cont_single").resolved_shapes["out"] == (3, 2, "?")
    loaded1 = load_outputs("out", run_folder=tmp_path / "cont_single")
    assert loaded1.shape == (2, None, 2, 0)
    assert isinstance(loaded1.flat_data, np.ma.MaskedArray)

    # Resume on k=1 -> resolves width=2 without lost or corrupted state
    res2 = pipe_single.map(
        inputs,
        run_folder=tmp_path / "cont_single",
        storage="dict",
        persist_memory=True,
        error_handling="continue",
        resume=True,
        fixed_indices={"k": 1},
        parallel=False,
    )
    assert res2["out"].output.shape == (2, None, 2, 2)
    assert res2["out"].output[0, :, 1].tolist() == [[1, 11]]
    assert res2["out"].output[1, :, 1].tolist() == [[2, 12], [3, 13]]

    # Part 1b: when downstream `final` persisted PropagatedErrorSnapshot, resume=True raises ValueError
    pipe_cont = Pipeline([compute, finish])
    res_d1 = pipe_cont.map(
        inputs,
        run_folder=tmp_path / "cont_down",
        storage="dict",
        persist_memory=True,
        error_handling="continue",
        fixed_indices={"k": 0},
        parallel=False,
    )
    assert res_d1["out"].output.contains_error
    assert all(isinstance(res_d1["final"].output[i, 0], PropagatedErrorSnapshot) for i in range(2))
    assert RunInfo.load(tmp_path / "cont_down").resolved_shapes["out"] == (3, 2, "?")
    with pytest.raises(ValueError, match="unresolved dynamic shape"):
        pipe_cont.map(
            inputs,
            run_folder=tmp_path / "cont_down",
            storage="dict",
            persist_memory=True,
            error_handling="continue",
            resume=True,
            fixed_indices={"k": 1},
            parallel=False,
        )

    # Part 2: Mid-run abort AFTER compute produces all-error unresolved '?'
    # (aborts before _maybe_persist_memory); subsequent resume succeeds cleanly!
    @pipefunc(output_name="abort_step", mapspec="k[k] -> abort_step[k]")
    def abort_after_compute(k: int) -> int:
        if abort_downstream["abort"]:
            msg = "downstream abort"
            raise _SimulatedAbort(msg)
        return k + 1

    abort_downstream["abort"] = True
    pipe_abort = Pipeline([compute, abort_after_compute])
    with pytest.raises(_SimulatedAbort, match="downstream abort"):
        pipe_abort.map(
            inputs,
            run_folder=tmp_path / "abort",
            storage="dict",
            persist_memory=True,
            error_handling="continue",
            fixed_indices={"k": 0},
            parallel=False,
        )
    assert not (tmp_path / "abort" / "_ragged_pending_errors").exists()
    assert RunInfo.load(tmp_path / "abort").resolved_shapes["out"] == (3, 2, "?")

    # Resume on k=1 after mid-run abort resolves width=2 without lost or corrupted state
    abort_downstream["abort"] = False
    res_rec = pipe_abort.map(
        inputs,
        run_folder=tmp_path / "abort",
        storage="dict",
        persist_memory=True,
        error_handling="continue",
        resume=True,
        fixed_indices={"k": 1},
        parallel=False,
    )
    assert res_rec["out"].output.shape == (2, None, 2, 2)
    assert res_rec["out"].output[0, :, 1].tolist() == [[1, 11]]
    assert res_rec["out"].output[1, :, 1].tolist() == [[2, 12], [3, 13]]
    assert res_rec["abort_step"].output[1] == 2


@pytest.mark.parametrize("return_results", [True, False])
@pytest.mark.parametrize("mode", ["seq", "thread", "process"])
def test_r3_finding2_mixed_producer_drift_preserves_regular_storage_and_cleans_staging(
    tmp_path: Path,
    return_results: bool,
    mode: str,
) -> None:
    """Repair resume with drifted ragged lengths leaves regular count storage untouched."""
    import shutil

    mode_file = tmp_path / "mode.txt"
    mode_file.write_text("initial", encoding="utf-8")
    run_folder = tmp_path / "run"

    pipeline = Pipeline([_r3_mixed_producer_with_drift])
    inputs = {"x": [1, 2], "mode_file": str(mode_file)}

    # Run 1: persist valid chunks + count=[101, 202]
    pipeline.map(
        inputs,
        run_folder=run_folder,
        storage="file_array",
        return_results=return_results,
        parallel=False,
    )
    orig_chunks, orig_count = load_outputs("chunks", "count", run_folder=run_folder)
    assert orig_chunks.to_list() == [[10], [20, 21]]
    assert orig_count.tolist() == [101, 202]

    # Delete ONLY ragged storage to force a repair resume while count remains persisted
    shutil.rmtree(run_folder / "outputs" / "chunks")
    mode_file.write_text("drift", encoding="utf-8")

    if mode == "seq":
        with pytest.raises(ValueError, match="does not match persisted layout"):
            pipeline.map(
                inputs,
                run_folder=run_folder,
                storage="file_array",
                resume=True,
                return_results=return_results,
                parallel=False,
            )
    else:
        executor_cls = ThreadPoolExecutor if mode == "thread" else ProcessPoolExecutor
        with (
            executor_cls(max_workers=2) as executor,
            pytest.raises(ValueError, match="does not match persisted layout"),
        ):
            pipeline.map(
                inputs,
                run_folder=run_folder,
                storage="file_array",
                resume=True,
                return_results=return_results,
                parallel=True,
                executor=executor,
            )

    # Regular storage MUST be completely untouched (original [101, 202], never [901, 902])
    persisted_count = load_outputs("count", run_folder=run_folder)
    assert persisted_count.tolist() == [101, 202]
    # Staging directory MUST be cleaned up on validation failure
    assert not (run_folder / "_ragged_staging").exists()


def test_r3_finding2_mixed_producer_crash_recovery_reuses_staged_bundle(tmp_path: Path) -> None:
    """Crash recovery & pre-staged atomic bundle reuse for mixed ragged+regular producer."""
    # Part 1: Natural crash during parent 1 (regular output must NOT be written yet)
    fail_flag = {"fail": True}
    calls: list[int] = []

    @pipefunc(output_name=("chunks", "count"), mapspec="x[i] -> chunks[i, j*], count[i]")
    def split_and_count(x: int) -> tuple[list[int], int]:
        calls.append(x)
        if x == 1 and fail_flag["fail"]:
            msg = "crash on parent 1"
            raise RuntimeError(msg)
        return [x * 10 + j for j in range(x + 1)], (x + 1) * 100

    run1_dir = tmp_path / "crash_run"
    pipeline = Pipeline([split_and_count])
    with pytest.raises(RuntimeError, match="crash on parent 1"):
        pipeline.map(
            {"x": [0, 1]},
            run_folder=run1_dir,
            storage="file_array",
            return_results=False,
            parallel=False,
        )

    # Parent 0 was staged atomically; regular storage has NO files written yet!
    staging_dir = ragged_staging_dir(run1_dir, ("chunks", "count"))
    assert (staging_dir / "0.cloudpickle").is_file()
    count_dir = run1_dir / "outputs" / "count"
    assert not count_dir.exists() or not any(count_dir.rglob("*.cloudpickle"))

    fail_flag["fail"] = False
    pipeline.map(
        {"x": [0, 1]},
        run_folder=run1_dir,
        storage="file_array",
        return_results=False,
        resume=True,
        parallel=False,
    )
    assert calls == [0, 1, 1]  # Parent 0 was NOT recomputed
    chunks, count = load_outputs("chunks", "count", run_folder=run1_dir)
    assert chunks.to_list() == [[0], [10, 11]]
    assert count.tolist() == [100, 200]
    assert not (run1_dir / "_ragged_staging").exists()

    # Part 2: Direct stage_producer_parent pre-staging with count absent from regular storage
    calls2: list[int] = []

    @pipefunc(output_name=("chunks", "count"), mapspec="x[i] -> chunks[i, j*], count[i]")
    def produce2(x: int) -> tuple[list[int], int]:
        calls2.append(x)
        return [x * 5, x * 5 + 1], x * 10

    run2_dir = tmp_path / "prestaged_run"
    pipeline2 = Pipeline([produce2])
    RunInfo.create(
        run2_dir,
        pipeline2,
        {"x": [0, 2]},
        storage="file_array",
        resume=False,
    )
    staging_dir2 = ragged_staging_dir(run2_dir, ("chunks", "count"))
    stage_producer_parent(
        staging_dir2,
        0,
        {"chunks": ([100, 101], False)},
        {"count": 777},
    )
    assert not (run2_dir / "outputs" / "count").exists()

    pipeline2.map(
        {"x": [0, 2]},
        run_folder=run2_dir,
        storage="file_array",
        return_results=False,
        resume=True,
        parallel=False,
    )
    assert calls2 == [2]  # Parent 0 was NOT recomputed
    chunks2, count2 = load_outputs("chunks", "count", run_folder=run2_dir)
    assert chunks2.to_list() == [[100, 101], [10, 11]]
    assert count2.tolist() == [777, 20]
    assert not (run2_dir / "_ragged_staging").exists()


def _assert_slice_matches_reference(actual: Any, expected: Any, *, masked: bool) -> None:
    if isinstance(expected, np.ma.core.MaskedConstant):
        assert actual is np.ma.masked
        return
    if not isinstance(expected, np.ndarray):
        assert not isinstance(actual, np.ndarray)
        assert actual == expected
        return
    assert isinstance(actual, np.ndarray)
    assert isinstance(actual, np.ma.MaskedArray) is masked
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    if masked:
        assert np.array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
        valid = ~np.ma.getmaskarray(expected)
        assert actual.data[valid].tolist() == expected.data[valid].tolist()
    else:
        assert actual.tolist() == expected.tolist()


def test_r3_finding3_read_unresolved_ragged_slice_matches_flat_reference() -> None:
    """read_unresolved_ragged_slice matches read_ragged_storage_flat(...)[key] across all modes."""
    err_a = ErrorSnapshot(lambda: None, ValueError("a"), (), {})
    err_b = ErrorSnapshot(lambda: None, ValueError("b"), (), {})
    err_c = ErrorSnapshot(lambda: None, ValueError("c"), (), {})

    cases: list[tuple[DictArray, dict[int, Any] | None, list[tuple[Any, ...]]]] = [
        # 1. Standard 1D ext + 1D unresolved int
        (
            DictArray(None, shape=(6,), internal_shape=("?",), shape_mask=(True, False)),
            {0: err_a, 3: err_b, 5: err_c},
            [
                (0, 0),
                (1, 0),
                (-1, 0),
                (3, slice(None)),
                (2, slice(None)),
                (slice(1, 5), slice(None)),
                (slice(5, 0, -2), 0),
                (slice(2, 2), slice(None)),
                (np.array([5, 1, 3, 0, 5], dtype=np.intp), slice(None)),
                (np.array([-1, 0], dtype=np.intp), 0),
                (np.array([], dtype=np.intp), slice(None)),
                (np.array(3, dtype=np.intp), 0),
                (np.array(2, dtype=np.intp), 0),
                (3,),
                (),
            ],
        ),
        # 2. Multi-dim ext + unresolved int
        (
            DictArray(None, shape=(4, 3), internal_shape=("?",), shape_mask=(True, True, False)),
            {0: err_a, 5: err_b, 11: err_c},
            [
                (0, 0, 0),
                (1, 2, 0),
                (1, 1, 0),
                (-1, -1, slice(None)),
                (1, slice(None), slice(None)),
                (slice(None), 2, 0),
                (slice(0, 3, 2), slice(2, 0, -1), slice(None)),
                (np.array([0, 3, 1], dtype=np.intp), 2, slice(None)),
                (np.array([0, 3], dtype=np.intp), slice(None), 0),
                (np.array([[0, 1], [3, 2]], dtype=np.intp), np.array([0, 2], dtype=np.intp), 0),
                (slice(None), np.array([2, 0], dtype=np.intp), slice(None)),
            ],
        ),
        # 3. Interleaved shape_mask: (int?, ext0, int2, ext1)
        (
            DictArray(
                None,
                shape=(3, 2),
                internal_shape=("?", 2),
                shape_mask=(False, True, False, True),
            ),
            {1: err_a, 4: err_b},
            [
                (0, 0, 1, 1),
                (0, 0, 0, 0),
                (slice(None), 2, slice(None), 0),
                (0, slice(None), slice(None), 1),
                (slice(None), slice(0, 2), 1, slice(None)),
                (slice(None), np.array([2, 0, 2], dtype=np.intp), slice(None), 0),
                (0, np.array([0, 2], dtype=np.intp), slice(None), np.array([1, 0], dtype=np.intp)),
                (np.array([0, 0], dtype=np.intp), slice(1, 3), slice(None), 0),
            ],
        ),
        # 4. Empty ephemeral_errors (view_int '?' -> 0)
        (
            DictArray(None, shape=(4,), internal_shape=("?",), shape_mask=(True, False)),
            None,
            [
                (0, slice(None)),
                (slice(1, 3), slice(None)),
                (np.array([0, 2], dtype=np.intp), slice(None)),
                (np.array([], dtype=np.intp), slice(None)),
            ],
        ),
        # 5. Unresolved external dim '?' -> 0
        (
            DictArray(None, shape=("?",), internal_shape=("?",), shape_mask=(True, False)),
            {0: err_a},
            [
                (slice(None), slice(None)),
                (np.array([], dtype=np.intp), slice(None)),
            ],
        ),
    ]

    for storage, errs, keys in cases:
        for masked in (True, False):
            ref_flat = read_ragged_storage_flat(storage, ephemeral_errors=errs, masked=masked)
            for key in keys:
                expected = ref_flat[key]
                actual = read_unresolved_ragged_slice(
                    storage,
                    key,
                    ephemeral_errors=errs,
                    masked=masked,
                )
                _assert_slice_matches_reference(actual, expected, masked=masked)

    # Unresolved internal '?' integer index does not bounds-check against placeholder width 0/1
    s_dyn = DictArray(None, shape=(3,), internal_shape=("?",), shape_mask=(True, False))
    assert (
        read_unresolved_ragged_slice(s_dyn, (0, 1), ephemeral_errors={0: err_a}, masked=True)
        is err_a
    )
    assert (
        read_unresolved_ragged_slice(s_dyn, (1, 1), ephemeral_errors={0: err_a}, masked=True)
        is np.ma.masked
    )
    assert (
        read_unresolved_ragged_slice(s_dyn, (0, 1), ephemeral_errors=None, masked=True)
        is np.ma.masked
    )
    assert read_unresolved_ragged_slice(s_dyn, (0, 1), ephemeral_errors=None, masked=False) is None

    sliced_dyn = read_unresolved_ragged_slice(
        s_dyn,
        (slice(0, 2), 1),
        ephemeral_errors={0: err_a},
        masked=True,
    )
    assert isinstance(sliced_dyn, np.ma.MaskedArray)
    assert sliced_dyn.shape == (2,)
    assert sliced_dyn.mask.tolist() == [False, True]
    assert sliced_dyn.data[0] is err_a

    # Out-of-bounds IndexError still enforced on external dims and known integer internal dims
    for bad_key in [(3, 0), (-4, 0), (0, 0, 0), (np.array([3], dtype=np.intp), 0)]:
        with pytest.raises(IndexError):
            read_unresolved_ragged_slice(s_dyn, bad_key, ephemeral_errors={0: err_a}, masked=True)

    s_mixed_int = DictArray(
        None,
        shape=(3,),
        internal_shape=("?", 2),
        shape_mask=(True, False, False),
    )
    assert (
        read_unresolved_ragged_slice(
            s_mixed_int,
            (0, 5, 1),
            ephemeral_errors={0: err_a},
            masked=True,
        )
        is err_a
    )
    bad_known_int_keys: list[tuple[int | slice, ...]] = [(0, 1, 2), (slice(0, 2), 1, 2)]
    for bad_known_int_key in bad_known_int_keys:
        with pytest.raises(IndexError):
            read_unresolved_ragged_slice(
                s_mixed_int,
                bad_known_int_key,
                ephemeral_errors={0: err_a},
                masked=True,
            )


@pytest.mark.parametrize("return_results", [True, False])
def test_r3_finding3_all_error_chain_is_linear_no_quadratic_flat_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    return_results: bool,
) -> None:
    """All-error '?' chain v[i, j*, :] -> w[i, j*] with N>=1000 does 0 flat reads during selection."""
    import pipefunc.map._ragged_io as ragged_io
    import pipefunc.map._run_ragged as run_ragged

    n_parents = 16
    per_parent = 64  # N = 1024 elements total
    chunks_in = RaggedArray.from_lists(
        [[p * per_parent + j for j in range(per_parent)] for p in range(n_parents)],
    )
    assert chunks_in.total == 1024

    @pipefunc(output_name="v", mapspec="chunks[i, j*] -> v[i, j*, p]", internal_shape="?")
    def produce_v(chunks: int) -> np.ndarray:
        msg = f"fail v for {chunks}"
        raise ValueError(msg)

    @pipefunc(output_name="w", mapspec="v[i, j*, :] -> w[i, j*]")
    def consume_w(v: np.ndarray) -> int:
        return int(np.sum(v))

    @pipefunc(output_name="r", mapspec="v[i, :, :] -> r[i]")
    def reduce_r(v: np.ndarray) -> int:
        return int(np.sum(v))

    calls = {"count": 0}
    orig_flat = ragged_io.read_ragged_storage_flat

    def spy_flat(*args: Any, **kwargs: Any) -> np.ndarray:
        calls["count"] += 1
        return orig_flat(*args, **kwargs)

    monkeypatch.setattr(ragged_io, "read_ragged_storage_flat", spy_flat)
    monkeypatch.setattr(run_ragged, "read_ragged_storage_flat", spy_flat)

    pipeline = Pipeline([produce_v, consume_w, reduce_r])
    res = pipeline.map(
        {"chunks": chunks_in},
        run_folder=tmp_path,
        storage="file_array",
        error_handling="continue",
        return_results=return_results,
        parallel=False,
    )

    # O(1) cached flat reads (one per downstream step, independent of N=1024).
    # When return_results=True, read_ragged_storage_array calls it once more for v's returned view.
    expected_calls = 3 if return_results else 2
    assert calls["count"] == expected_calls

    if return_results:
        w_out = res["w"].output
        r_out = res["r"].output
    else:
        w_out, r_out = load_outputs("w", "r", run_folder=tmp_path)

    assert isinstance(w_out, RaggedArray)
    assert w_out.total == 1024
    assert all(isinstance(x, PropagatedErrorSnapshot) for x in w_out.flat_data)
    assert len(r_out) == n_parents
    assert all(isinstance(x, PropagatedErrorSnapshot) for x in r_out)


# ===========================================================================
# Round 4 Regression Tests (Findings 1 & 2)
# ===========================================================================


def _snapshot_disk_tree(
    root: Path,
) -> tuple[list[str], dict[str, bytes], dict[str, int]]:
    """Snapshot directory tree, file bytes, and `outputs/` mtimes.

    Output storage under `outputs/` must remain completely untouched (bytes and
    mtimes) on a rejected resume; `RunInfo.load()`'s pre-existing constructor
    re-dumps `run_info.json` with identical bytes, so mtimes are checked
    specifically under `outputs/`.
    """
    dirs = [str(path.relative_to(root)) for path in sorted(root.rglob("*")) if path.is_dir()]
    files = {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
    outputs_dir = root / "outputs"
    output_mtimes = (
        {
            str(path.relative_to(root)): path.stat().st_mtime_ns
            for path in sorted(outputs_dir.rglob("*"))
            if path.is_file()
        }
        if outputs_dir.exists()
        else {}
    )
    return dirs, files, output_mtimes


@pytest.mark.parametrize("storage", ["file_array", "zarr_file_array", "dict"])
def test_r4_finding1_reject_resume_with_persisted_downstream_propagated_errors(
    tmp_path: Path,
    storage: str,
) -> None:
    """Reject resume=True without mutating disk when unresolved '?' has persisted downstream errors."""
    if storage == "zarr_file_array" and not has_zarr:
        pytest.skip("zarr not installed")

    failing = {"flag": True}

    @pipefunc(output_name="v", mapspec="chunks[i, j*] -> v[i, j*, p]", internal_shape="?")
    def produce_v(chunks: int) -> np.ndarray:
        if failing["flag"]:
            msg = f"transient failure for {chunks}"
            raise RuntimeError(msg)
        return np.array([chunks, chunks * 2])

    @pipefunc(output_name="w", mapspec="v[i, j*, :] -> w[i, j*]")
    def sum_v(v: np.ndarray) -> int:
        return int(np.sum(v))

    pipeline = Pipeline([produce_v, sum_v])
    inputs = {"chunks": RaggedArray.from_lists([[10], [20]])}

    res1 = pipeline.map(
        inputs,
        run_folder=tmp_path,
        storage=storage,
        persist_memory=(storage == "dict"),
        error_handling="continue",
        parallel=False,
    )
    assert res1["v"].output.contains_error
    assert all(isinstance(x, PropagatedErrorSnapshot) for x in res1["w"].output.flat_data)
    assert RunInfo.load(tmp_path).resolved_shapes["v"] == (2, "?")

    before = _snapshot_disk_tree(tmp_path)

    # Transient failure clears; resume=True (even with resume_validation="skip") MUST fail fast
    failing["flag"] = False
    for resume_validation in ("auto", "skip"):
        with pytest.raises(
            ValueError,
            match=r"'v'.*unresolved dynamic shape.*'w'.*persisted results",
        ):
            pipeline.map(
                inputs,
                run_folder=tmp_path,
                storage=storage,
                persist_memory=(storage == "dict"),
                error_handling="continue",
                resume=True,
                resume_validation=resume_validation,  # type: ignore[arg-type]
                parallel=False,
            )
        assert _snapshot_disk_tree(tmp_path) == before

    # Fresh run (resume=False) succeeds with true values
    res_fresh = pipeline.map(
        inputs,
        run_folder=tmp_path,
        storage=storage,
        persist_memory=(storage == "dict"),
        error_handling="continue",
        resume=False,
        parallel=False,
    )
    assert res_fresh["v"].output.to_list() == [[[10, 20]], [[20, 40]]]
    assert res_fresh["w"].output.to_list() == [[30], [60]]


def test_r4_finding1_reject_resume_transitive_downstream(tmp_path: Path) -> None:
    """Reject resume across transitive unresolved chain v -> w(internal_shape='?') -> z."""
    inputs = {"chunks": RaggedArray.from_lists([[10], [20]])}
    failing = {"flag": True}

    @pipefunc(output_name="v", mapspec="chunks[i, j*] -> v[i, j*, p]", internal_shape="?")
    def make_v(chunks: int) -> np.ndarray:
        if failing["flag"]:
            msg = f"fail {chunks}"
            raise RuntimeError(msg)
        return np.array([chunks, chunks + 1])

    @pipefunc(output_name="w", mapspec="v[i, j*, :] -> w[i, j*, q]", internal_shape="?")
    def make_w(v: np.ndarray) -> np.ndarray:
        return v * 2

    @pipefunc(output_name="z", mapspec="w[i, j*, :] -> z[i, j*]")
    def make_z(w: np.ndarray) -> int:
        return int(np.sum(w))

    pipeline = Pipeline([make_v, make_w, make_z])
    pipeline.map(
        inputs,
        run_folder=tmp_path,
        storage="file_array",
        error_handling="continue",
        parallel=False,
    )
    assert RunInfo.load(tmp_path).resolved_shapes["v"] == (2, "?")
    assert RunInfo.load(tmp_path).resolved_shapes["w"] == (2, "?")
    before = _snapshot_disk_tree(tmp_path)

    failing["flag"] = False
    with pytest.raises(ValueError, match=r"'v'.*'z'.*persisted results"):
        pipeline.map(
            inputs,
            run_folder=tmp_path,
            storage="file_array",
            error_handling="continue",
            resume=True,
            parallel=False,
        )
    assert _snapshot_disk_tree(tmp_path) == before


@pytest.mark.parametrize("storage", ["file_array", "zarr_file_array", "dict"])
def test_r4_finding1_reject_resume_fixed_internal_shape_downstream(
    tmp_path: Path,
    storage: str,
) -> None:
    """Reject resume when downstream with fixed internal_shape=(2,) persisted error ndarrays."""
    if storage == "zarr_file_array" and not has_zarr:
        pytest.skip("zarr not installed")

    inputs = {"chunks": RaggedArray.from_lists([[10], [20]])}
    failing = {"flag": True}

    @pipefunc(output_name="v", mapspec="chunks[i, j*] -> v[i, j*, p]", internal_shape="?")
    def make_v(chunks: int) -> np.ndarray:
        if failing["flag"]:
            msg = f"fail {chunks}"
            raise RuntimeError(msg)
        return np.array([chunks, chunks + 1])

    @pipefunc(output_name="w", mapspec="v[i, j*, :] -> w[i, j*, q]", internal_shape=(2,))
    def make_w(v: np.ndarray) -> np.ndarray:
        return np.array([int(np.sum(v)), int(np.sum(v)) + 1])

    pipeline = Pipeline([make_v, make_w])
    pipeline.map(
        inputs,
        run_folder=tmp_path,
        storage=storage,
        persist_memory=(storage == "dict"),
        error_handling="continue",
        parallel=False,
    )
    before = _snapshot_disk_tree(tmp_path)

    failing["flag"] = False
    with pytest.raises(ValueError, match=r"'v'.*'w'.*persisted results"):
        pipeline.map(
            inputs,
            run_folder=tmp_path,
            storage=storage,
            persist_memory=(storage == "dict"),
            error_handling="continue",
            resume=True,
            parallel=False,
        )
    assert _snapshot_disk_tree(tmp_path) == before


def test_r4_finding1_reject_resume_non_mapspec_downstream_and_subpipeline(tmp_path: Path) -> None:
    """Reject resume for non-mapspec downstream (v -> whole), including output_names=['v']."""
    inputs = {"chunks": RaggedArray.from_lists([[10], [20]])}
    failing = {"flag": True}

    @pipefunc(output_name="v", mapspec="chunks[i, j*] -> v[i, j*, p]", internal_shape="?")
    def make_v(chunks: int) -> np.ndarray:
        if failing["flag"]:
            msg = f"fail {chunks}"
            raise RuntimeError(msg)
        return np.array([chunks, chunks + 1])

    @pipefunc(output_name="whole")
    def consume_whole(v: RaggedArray) -> int:
        return v.total

    pipeline = Pipeline([make_v, consume_whole])
    res = pipeline.map(
        inputs,
        run_folder=tmp_path,
        storage="file_array",
        error_handling="continue",
        parallel=False,
    )
    assert isinstance(res["whole"].output, PropagatedErrorSnapshot)
    before = _snapshot_disk_tree(tmp_path)

    failing["flag"] = False
    for output_names in (None, ["v"]):
        with pytest.raises(ValueError, match=r"'v'.*'whole'.*persisted results"):
            pipeline.map(
                inputs,
                run_folder=tmp_path,
                storage="file_array",
                error_handling="continue",
                resume=True,
                output_names=output_names,
                parallel=False,
            )
        assert _snapshot_disk_tree(tmp_path) == before


def test_r4_finding1_safe_resume_empty_row_without_persisted_downstream(tmp_path: Path) -> None:
    """Empty-row partial slice leaves v unresolved with no downstream persisted; resume succeeds."""

    @pipefunc(output_name="v", mapspec="chunks[i, j*] -> v[i, j*, p]", internal_shape="?")
    def produce_v(chunks: int) -> np.ndarray:
        return np.array([chunks, chunks * 2])

    pipeline = Pipeline([produce_v])
    inputs = {"chunks": RaggedArray.from_lists([[], [20]])}

    pipeline.map(
        inputs,
        run_folder=tmp_path,
        storage="file_array",
        error_handling="continue",
        fixed_indices={"i": 0},
        parallel=False,
    )
    assert RunInfo.load(tmp_path).resolved_shapes["v"] == (1, "?")

    res2 = pipeline.map(
        inputs,
        run_folder=tmp_path,
        storage="file_array",
        error_handling="continue",
        resume=True,
        fixed_indices={"i": 1},
        parallel=False,
    )
    assert RunInfo.load(tmp_path).resolved_shapes["v"] == (1, 2)
    assert res2["v"].output[1].tolist() == [[20, 40]]

    res3 = pipeline.map(
        inputs,
        run_folder=tmp_path,
        storage="file_array",
        error_handling="continue",
        resume=True,
        parallel=False,
    )
    assert res3["v"].output.to_list() == [[], [[20, 40]]]


@pytest.mark.parametrize("storage", ["file_array", "dict", "zarr_file_array"])
def test_r4_finding2_all_error_consumer_with_sibling_weights_axis(
    tmp_path: Path,
    storage: str,
) -> None:
    """All-error '?' consumer followed by v[i, j*, p], weights[p] -> w[i, j*, p] propagates all p."""
    if storage == "zarr_file_array" and not has_zarr:
        pytest.skip("zarr not installed")

    @pipefunc(output_name="v", mapspec="chunks[i, j*] -> v[i, j*, p]", internal_shape="?")
    def always_fail(chunks: int) -> np.ndarray:
        msg = f"fail {chunks}"
        raise RuntimeError(msg)

    @pipefunc(output_name="w", mapspec="v[i, j*, p], weights[p] -> w[i, j*, p]")
    def scale(v: int, weights: int) -> int:
        return v * weights

    pipeline = Pipeline([always_fail, scale])
    res = pipeline.map(
        {
            "chunks": RaggedArray.from_lists([[10], [20]]),
            "weights": [2, 3],
        },
        run_folder=tmp_path,
        storage=storage,
        persist_memory=(storage == "dict"),
        error_handling="continue",
        parallel=False,
    )

    w_out = res["w"].output
    assert isinstance(w_out, RaggedArray)
    assert w_out.shape == (2, None, 2)
    for i in range(2):
        for p_idx in range(2):
            assert isinstance(w_out[i, 0, p_idx], PropagatedErrorSnapshot)

    loaded_w = load_outputs("w", run_folder=tmp_path)
    assert isinstance(loaded_w, RaggedArray)
    assert loaded_w.shape == (2, None, 2)
    for i in range(2):
        for p_idx in range(2):
            assert isinstance(loaded_w[i, 0, p_idx], PropagatedErrorSnapshot)


@pytest.mark.parametrize("storage", ["file_array", "dict", "zarr_file_array"])
def test_r4_finding2_all_error_reducers_with_and_without_weights_axis(
    tmp_path: Path,
    storage: str,
) -> None:
    """Reducers with sibling weights propagate all p; reducer without weights raises ValueError."""
    if storage == "zarr_file_array" and not has_zarr:
        pytest.skip("zarr not installed")

    @pipefunc(output_name="v", mapspec="chunks[i, j*] -> v[i, j*, p]", internal_shape="?")
    def always_fail(chunks: int) -> np.ndarray:
        msg = f"fail {chunks}"
        raise RuntimeError(msg)

    @pipefunc(output_name="r_single", mapspec="v[i, :, p], weights[p] -> r_single[i, p]")
    def reduce_single(v: np.ndarray, weights: int) -> int:
        return int(np.sum(v)) * weights

    @pipefunc(output_name="r_multi", mapspec="v[:, :, p], weights[p] -> r_multi[p]")
    def reduce_multi(v: RaggedArray, weights: int) -> int:
        return v.total * weights

    inputs = {
        "chunks": RaggedArray.from_lists([[10], [20]]),
        "weights": [2, 3],
    }

    pipe_weights = Pipeline([always_fail, reduce_single, reduce_multi])
    res = pipe_weights.map(
        inputs,
        run_folder=tmp_path / "with_weights",
        storage=storage,
        persist_memory=(storage == "dict"),
        error_handling="continue",
        parallel=False,
    )
    assert res["r_single"].output.shape == (2, 2)
    for i in range(2):
        for p_idx in range(2):
            assert isinstance(res["r_single"].output[i, p_idx], PropagatedErrorSnapshot)
    assert res["r_multi"].output.shape == (2,)
    for p_idx in range(2):
        assert isinstance(res["r_multi"].output[p_idx], PropagatedErrorSnapshot)

    # Reducer without any input providing `p` raises ValueError (NOT AssertionError)
    @pipefunc(output_name="r_unresolved", mapspec="v[i, :, p] -> r_unresolved[i, p]")
    def reduce_no_weights(v: np.ndarray) -> int:
        return int(np.sum(v))

    pipe_no_weights = Pipeline([always_fail, reduce_no_weights])
    with pytest.raises(ValueError, match="Cannot resolve external shape"):
        pipe_no_weights.map(
            {"chunks": RaggedArray.from_lists([[10], [20]])},
            run_folder=tmp_path / "no_weights",
            storage=storage,
            persist_memory=(storage == "dict"),
            error_handling="continue",
            parallel=False,
        )


# ===========================================================================
# Round 5 Regression Tests (Findings 1 & 2)
# ===========================================================================


@pytest.mark.parametrize("storage", ["file_array", "dict", "zarr_file_array"])
def test_r5_finding1_reject_resume_with_persisted_placeholder_downstream(
    tmp_path: Path,
    storage: str,
) -> None:
    """Reject resume when downstream persisted a successful result derived from placeholder shape."""
    if storage == "zarr_file_array" and not has_zarr:
        pytest.skip("zarr not installed")

    @pipefunc(output_name="v", mapspec="chunks[i, j*] -> v[i, j*, p]", internal_shape="?")
    def produce_v(chunks: int) -> np.ndarray:
        return np.array([chunks, 2 * chunks])

    @pipefunc(output_name="width", mapspec="v[i, :, :] -> width[i]")
    def get_width(v: np.ndarray) -> int:
        return int(v.shape[-1])

    pipeline = Pipeline([produce_v, get_width])
    inputs = {"chunks": RaggedArray.from_lists([[], [10]])}
    map_kw: dict[str, Any] = {
        "storage": storage,
        "persist_memory": (storage == "dict"),
        "parallel": False,
    }

    # Run 1: empty row i=0 leaves v unresolved (1, "?") and persists width[0]=0 from placeholder
    res1 = pipeline.map(inputs, run_folder=tmp_path, fixed_indices={"i": 0}, **map_kw)
    assert RunInfo.load(tmp_path).resolved_shapes["v"] == (1, "?")
    assert res1["width"].output[0] == 0

    before = _snapshot_disk_tree(tmp_path)

    # Run 2: full resume (auto & skip, with and without fixed_indices) MUST reject
    fixed_choices: tuple[dict[str, int | slice] | None, ...] = (None, {"i": 1})
    for resume_validation in ("auto", "skip"):
        for fixed_indices in fixed_choices:
            with pytest.raises(
                ValueError,
                match=r"'v'.*unresolved dynamic shape.*'width'.*persisted results",
            ):
                pipeline.map(
                    inputs,
                    run_folder=tmp_path,
                    resume=True,
                    resume_validation=resume_validation,  # type: ignore[arg-type]
                    fixed_indices=fixed_indices,
                    **map_kw,
                )
            assert _snapshot_disk_tree(tmp_path) == before

        # Subpipeline resume with output_names=["v"] also rejects with ValueError
        with pytest.raises(ValueError, match="`MapSpec`s do not match previous run"):
            pipeline.map(
                inputs,
                run_folder=tmp_path,
                output_names=["v"],
                resume=True,
                resume_validation=resume_validation,  # type: ignore[arg-type]
                **map_kw,
            )
        assert _snapshot_disk_tree(tmp_path) == before

    # Fresh run computes the true [2, 2] widths
    res_fresh = pipeline.map(inputs, run_folder=tmp_path, resume=False, **map_kw)
    assert res_fresh["width"].output.tolist() == [2, 2]
    assert res_fresh["v"].output.to_list() == [[], [[10, 20]]]


def test_r5_finding2_unrelated_omitted_branch_allows_subpipeline_resume(tmp_path: Path) -> None:
    """Unrelated non-mapped branches (error or normal) do not block resuming subpipeline `v`."""

    @pipefunc(output_name="v", mapspec="chunks[i, j*] -> v[i, j*, p]", internal_shape="?")
    def produce_v(chunks: int) -> np.ndarray:
        return np.array([chunks, 2 * chunks])

    @pipefunc(output_name="other", bound={"t": 0})
    def fail(t: int) -> int:
        msg = f"fail {t}"
        raise RuntimeError(msg)

    @pipefunc(output_name="independent")
    def indep(other: int) -> int:
        return other + 1

    @pipefunc(output_name="normal_indep", bound={"s": 42})
    def ok_branch(s: int) -> int:
        return s + 1

    pipeline = Pipeline([produce_v, fail, indep, ok_branch])
    inputs = {"chunks": RaggedArray.from_lists([[], [10]])}

    for subdir, resume_validation, use_explicit_subpipeline in [
        ("auto", "auto", False),
        ("skip", "skip", False),
        ("explicit_subpipeline", "auto", True),
    ]:
        rf = tmp_path / subdir
        res1 = pipeline.map(
            inputs,
            run_folder=rf,
            storage="file_array",
            error_handling="continue",
            fixed_indices={"i": 0},
            parallel=False,
        )
        assert isinstance(res1["independent"].output, PropagatedErrorSnapshot)
        assert res1["normal_indep"].output == 43
        ri1 = RunInfo.load(rf)
        assert ri1.resolved_shapes["v"] == (1, "?")
        assert "v" not in ri1.ragged_dependents

        if use_explicit_subpipeline:
            sub = pipeline.subpipeline(output_names={"v"})
            res2 = sub.map(
                inputs,
                run_folder=rf,
                storage="file_array",
                error_handling="continue",
                resume=True,
                resume_validation=resume_validation,  # type: ignore[arg-type]
                fixed_indices={"i": 1},
                parallel=False,
            )
        else:
            res2 = pipeline.map(
                inputs,
                run_folder=rf,
                output_names=["v"],
                storage="file_array",
                error_handling="continue",
                resume=True,
                resume_validation=resume_validation,  # type: ignore[arg-type]
                fixed_indices={"i": 1},
                parallel=False,
            )
        assert RunInfo.load(rf).resolved_shapes["v"] == (1, 2)
        assert res2["v"].output[1].tolist() == [[10, 20]]

    # Also verify default-arg `fail(t=0)` variant succeeds under resume_validation="skip"
    @pipefunc(output_name="other")
    def fail_default(t: int = 0) -> int:
        msg = f"fail {t}"
        raise RuntimeError(msg)

    pipe_default = Pipeline([produce_v, fail_default, indep])
    rf_def = tmp_path / "default_skip"
    res_def1 = pipe_default.map(
        inputs,
        run_folder=rf_def,
        storage="file_array",
        error_handling="continue",
        fixed_indices={"i": 0},
        parallel=False,
    )
    assert isinstance(res_def1["independent"].output, PropagatedErrorSnapshot)
    res_def2 = pipe_default.map(
        inputs,
        run_folder=rf_def,
        output_names=["v"],
        storage="file_array",
        error_handling="continue",
        resume=True,
        resume_validation="skip",
        fixed_indices={"i": 1},
        parallel=False,
    )
    assert RunInfo.load(rf_def).resolved_shapes["v"] == (1, 2)
    assert res_def2["v"].output[1].tolist() == [[10, 20]]


def test_r5_finding2_dependent_omitted_non_mapspec_branch_rejects_subpipeline_resume(
    tmp_path: Path,
) -> None:
    """Dependent non-mapped summary(v) rejects both output_names=['v'] and explicit subpipeline."""

    @pipefunc(output_name="v", mapspec="chunks[i, j*] -> v[i, j*, p]", internal_shape="?")
    def produce_v(chunks: int) -> np.ndarray:
        return np.array([chunks, 2 * chunks])

    @pipefunc(output_name="summary")
    def summarize_whole(v: RaggedArray) -> int:
        last = v.shape[-1]
        assert isinstance(last, int)
        return last

    pipeline = Pipeline([produce_v, summarize_whole])
    # All-empty chunks keeps v unresolved (0, "?") while summary(v) persists normal value 0
    inputs = {"chunks": RaggedArray.from_lists([[], []])}

    rf = tmp_path / "persisted"
    res1 = pipeline.map(
        inputs,
        run_folder=rf,
        storage="file_array",
        parallel=False,
    )
    assert res1["summary"].output == 0
    ri1 = RunInfo.load(rf)
    assert ri1.resolved_shapes["v"] == (0, "?")
    assert ri1.ragged_dependents["v"] == ("summary",)

    before = _snapshot_disk_tree(rf)
    sub = pipeline.subpipeline(output_names={"v"})

    for resume_validation in ("auto", "skip"):
        with pytest.raises(
            ValueError,
            match=r"'v'.*unresolved dynamic shape.*'summary'.*persisted results",
        ):
            pipeline.map(
                inputs,
                run_folder=rf,
                output_names=["v"],
                storage="file_array",
                resume=True,
                resume_validation=resume_validation,  # type: ignore[arg-type]
                parallel=False,
            )
        assert _snapshot_disk_tree(rf) == before

        with pytest.raises(
            ValueError,
            match=r"'v'.*unresolved dynamic shape.*'summary'.*persisted results",
        ):
            sub.map(
                inputs,
                run_folder=rf,
                storage="file_array",
                resume=True,
                resume_validation=resume_validation,  # type: ignore[arg-type]
                parallel=False,
            )
        assert _snapshot_disk_tree(rf) == before

    # Chained subpipeline resume preserves ragged_dependents even when summary never persisted yet
    @pipefunc(output_name="summary")
    def abort_summary(v: RaggedArray) -> int:
        msg = "aborted before persisting summary"
        raise RuntimeError(msg)

    pipe_abort = Pipeline([produce_v, abort_summary])
    rf_chain = tmp_path / "chained"
    with pytest.raises(RuntimeError, match="aborted before persisting summary"):
        pipe_abort.map(
            inputs,
            run_folder=rf_chain,
            storage="file_array",
            parallel=False,
        )
    assert RunInfo.load(rf_chain).ragged_dependents["v"] == ("summary",)

    # Resume subpipeline while still unresolved -> must keep ragged_dependents["v"] == ("summary",)
    pipe_abort.map(
        inputs,
        run_folder=rf_chain,
        output_names=["v"],
        storage="file_array",
        resume=True,
        parallel=False,
    )
    assert RunInfo.load(rf_chain).ragged_dependents["v"] == ("summary",)


def test_r5_finding2_multi_output_sibling_consumer_not_treated_as_dependent(tmp_path: Path) -> None:
    """On multi-output (v, b), a consumer of only `b` is not treated as a dependent of `v`."""

    @pipefunc(output_name=("v", "b"), mapspec="chunks[i, j*] -> v[i, j*, p], b[i, j*, p]")
    def make_vb(chunks: int) -> tuple[np.ndarray, np.ndarray]:
        return np.array([chunks, 2 * chunks]), np.array([chunks + 1, chunks + 2])

    @pipefunc(output_name="c", mapspec="b[i, :, :] -> c[i]")
    def consume_b(b: np.ndarray) -> int:
        return int(b.shape[0])

    @pipefunc(output_name="c_twice", mapspec="c[i] -> c_twice[i]")
    def double_c(c: int) -> int:
        return c * 2

    pipeline = Pipeline([make_vb, consume_b, double_c])
    inputs = {"chunks": RaggedArray.from_lists([[], [10]])}
    int_shapes: dict[str, Any] = {"v": "?", "b": 2}

    rf = tmp_path / "sibling_only"
    res1 = pipeline.map(
        inputs,
        run_folder=rf,
        internal_shapes=int_shapes,
        storage="file_array",
        fixed_indices={"i": 0},
        parallel=False,
    )
    assert res1["c"].output[0] == 0
    assert res1["c_twice"].output[0] == 0
    ri1 = RunInfo.load(rf)
    assert ri1.resolved_shapes["v"] == (1, "?")
    assert ri1.resolved_shapes["b"] == (1, 2)
    assert "v" not in ri1.ragged_dependents
    assert ri1.ragged_dependents["b"] == ("c", "c_twice")

    # Resuming succeeds because c / c_twice depend only on b, not on unresolved v
    res2 = pipeline.map(
        inputs,
        run_folder=rf,
        internal_shapes=int_shapes,
        storage="file_array",
        resume=True,
        fixed_indices={"i": 1},
        parallel=False,
    )
    assert RunInfo.load(rf).resolved_shapes["v"] == (1, 2)
    assert res2["v"].output[1].tolist() == [[10, 20]]
    assert res2["b"].output[1].tolist() == [[11, 12]]
    assert res2["c"].output[1] == 1
    assert res2["c_twice"].output[1] == 2

    # By contrast, a consumer `d` of both (v, b) IS recorded under ragged_dependents["v"]
    @pipefunc(output_name="d", mapspec="v[i, :, :], b[i, :, :] -> d[i]")
    def consume_both(v: np.ndarray, b: np.ndarray) -> int:
        return int(v.shape[-1]) + int(b.shape[0])

    pipe_both = Pipeline([make_vb, consume_b, consume_both])
    rf_both = tmp_path / "both"
    pipe_both.map(
        inputs,
        run_folder=rf_both,
        internal_shapes=int_shapes,
        storage="file_array",
        fixed_indices={"i": 0},
        parallel=False,
    )
    ri_both = RunInfo.load(rf_both)
    assert ri_both.ragged_dependents["v"] == ("d",)
    assert ri_both.ragged_dependents["b"] == ("c", "d")
    with pytest.raises(
        ValueError,
        match=r"'v'.*unresolved dynamic shape.*'d'.*persisted results",
    ):
        pipe_both.map(
            inputs,
            run_folder=rf_both,
            internal_shapes=int_shapes,
            storage="file_array",
            resume=True,
            parallel=False,
        )


def test_r5_ragged_dependents_backward_compat_and_non_ragged_unchanged(tmp_path: Path) -> None:
    """Stripping ragged_dependents loads as {}, and non-ragged run_info.json omits it."""

    @pipefunc(output_name="v", mapspec="chunks[i, j*] -> v[i, j*, p]", internal_shape="?")
    def produce_v(chunks: int) -> np.ndarray:
        return np.array([chunks, 2 * chunks])

    @pipefunc(output_name="w", mapspec="v[i, :, :] -> w[i]")
    def sum_v(v: np.ndarray) -> int:
        return int(np.sum(v))

    rf_ragged = tmp_path / "ragged"
    Pipeline([produce_v, sum_v]).map(
        {"chunks": RaggedArray.from_lists([[10]])},
        run_folder=rf_ragged,
        storage="file_array",
        parallel=False,
    )
    info_path = RunInfo.path(rf_ragged)
    raw = json.loads(info_path.read_text())
    assert raw["ragged_dependents"] == {"chunks": ["v", "w"], "v": ["w"]}
    raw.pop("ragged_dependents")
    info_path.write_text(json.dumps(raw, indent=4))

    loaded_ragged = RunInfo.load(rf_ragged)
    assert loaded_ragged.ragged_dependents == {}

    @pipefunc(output_name="y", mapspec="x[i] -> y[i]")
    def double_x(x: int) -> int:
        return 2 * x

    rf_regular = tmp_path / "regular"
    Pipeline([double_x]).map(
        {"x": [1, 2, 3]},
        run_folder=rf_regular,
        storage="file_array",
        parallel=False,
    )
    regular_raw = json.loads(RunInfo.path(rf_regular).read_text())
    assert "ragged_dependents" not in regular_raw
    assert RunInfo.load(rf_regular).ragged_dependents == {}


def test_r5_shared_memory_dict_check_avoids_manager_and_empty_dict_false_positive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DictArray/SharedMemoryDictArray resume check reads pickle directly without Manager()."""
    import multiprocessing

    from pipefunc._utils import dump as pf_dump
    from pipefunc.map._run_info import _persisted_output_has_data
    from pipefunc.map._storage_array._dict import SharedMemoryDictArray

    @pipefunc(output_name="v", mapspec="chunks[i, j*] -> v[i, j*, p]", internal_shape="?")
    def produce_v(chunks: int) -> np.ndarray:
        return np.array([chunks, 2 * chunks])

    @pipefunc(output_name="width", mapspec="v[i, :, :] -> width[i]")
    def get_width(v: np.ndarray) -> int:
        return int(v.shape[-1])

    rf = tmp_path / "run"
    Pipeline([produce_v, get_width]).map(
        {"chunks": RaggedArray.from_lists([[], [10]])},
        run_folder=rf,
        storage="dict",
        persist_memory=False,
        fixed_indices={"i": 0},
        parallel=False,
    )
    old = RunInfo.load(rf)

    def _forbid_manager() -> Any:
        msg = "multiprocessing.Manager() must not be spawned during resume check"
        raise AssertionError(msg)

    monkeypatch.setattr(multiprocessing, "Manager", _forbid_manager)

    specs: dict[str, tuple[type[Any], tuple[Any, ...], tuple[bool, ...]]] = {
        "width": (SharedMemoryDictArray, (2,), (True,)),
    }
    dict_path = rf / "outputs" / "width" / "dict_array.cloudpickle"

    # Missing folder -> False
    assert _persisted_output_has_data(old, "width", specs) is False

    # Empty persisted dict `{}` -> False (no false positive)
    pf_dump({}, dict_path)
    assert _persisted_output_has_data(old, "width", specs) is False

    # Non-empty persisted dict -> True (without spawning Manager)
    pf_dump({(0,): 0}, dict_path)
    assert _persisted_output_has_data(old, "width", specs) is True


@pytest.mark.parametrize("storage", ["file_array", "dict", "zarr_file_array"])
@pytest.mark.parametrize("scheduling_strategy", ["generation", "eager"])
def test_r6_reject_resume_unresolved_sibling_with_persisted_downstream(
    tmp_path: Path,
    storage: str,
    scheduling_strategy: str,
) -> None:
    """Reject resume when unresolved `v` would overwrite persisted sibling `b` with stale `c`."""
    if storage == "zarr_file_array" and not has_zarr:
        pytest.skip("zarr not installed")

    failing = {"flag": True}

    @pipefunc(output_name=("v", "b"), mapspec="chunks[i, j*] -> v[i, j*, p], b[i, j*, p]")
    def make_vb(chunks: int) -> tuple[np.ndarray, np.ndarray]:
        if failing["flag"]:
            msg = f"fail {chunks}"
            raise RuntimeError(msg)
        return np.array([chunks, 2 * chunks]), np.array([chunks + 1, chunks + 2])

    @pipefunc(output_name="c", mapspec="b[i, j*, :] -> c[i, j*]")
    def consume_b(b: np.ndarray) -> int:
        return int(np.sum(b))

    pipeline = Pipeline([make_vb, consume_b])
    inputs = {"chunks": RaggedArray.from_lists([[10], [20]])}
    int_shapes: dict[str, Any] = {"v": "?", "b": 2}
    map_kw: dict[str, Any] = {
        "internal_shapes": int_shapes,
        "storage": storage,
        "persist_memory": (storage == "dict"),
        "error_handling": "continue",
        "scheduling_strategy": scheduling_strategy,
        "parallel": False,
    }

    res1 = pipeline.map(inputs, run_folder=tmp_path, **map_kw)
    ri1 = RunInfo.load(tmp_path)
    assert ri1.resolved_shapes["v"] == (2, "?")
    assert ri1.resolved_shapes["b"] == (2, 2)
    assert all(isinstance(x, ErrorSnapshot) for x in res1["b"].output[0, 0])
    assert all(isinstance(x, ErrorSnapshot) for x in res1["b"].output[1, 0])
    assert isinstance(res1["c"].output[0, 0], PropagatedErrorSnapshot)
    assert isinstance(res1["c"].output[1, 0], PropagatedErrorSnapshot)

    before = _snapshot_disk_tree(tmp_path)
    failing["flag"] = False
    sub = pipeline.subpipeline(output_names={"v", "b"})

    for resume_validation in ("auto", "skip"):
        with pytest.raises(
            ValueError,
            match=r"'v'.*unresolved dynamic shape.*co-produced sibling 'b'.*'c'.*persisted results",
        ):
            pipeline.map(
                inputs,
                run_folder=tmp_path,
                resume=True,
                resume_validation=resume_validation,  # type: ignore[arg-type]
                **map_kw,
            )
        assert _snapshot_disk_tree(tmp_path) == before

        with pytest.raises(ValueError, match="`MapSpec`s do not match previous run"):
            pipeline.map(
                inputs,
                run_folder=tmp_path,
                output_names=["v", "b"],
                resume=True,
                resume_validation=resume_validation,  # type: ignore[arg-type]
                **map_kw,
            )
        assert _snapshot_disk_tree(tmp_path) == before

        with pytest.raises(ValueError, match="`MapSpec`s do not match previous run"):
            sub.map(
                inputs,
                run_folder=tmp_path,
                resume=True,
                resume_validation=resume_validation,  # type: ignore[arg-type]
                **map_kw,
            )
        assert _snapshot_disk_tree(tmp_path) == before

    # Fresh run succeeds and produces exact recovered values
    res_fresh = pipeline.map(inputs, run_folder=tmp_path, resume=False, **map_kw)
    assert RunInfo.load(tmp_path).resolved_shapes["v"] == (2, 2)
    assert res_fresh["c"].output.to_list() == [[23], [43]]
    assert res_fresh["b"].output.to_list() == [[[11, 12]], [[21, 22]]]
    assert res_fresh["v"].output.to_list() == [[[10, 20]], [[20, 40]]]


def test_r6_non_mapspec_sibling_consumer_and_mixed_producer_tracked_dependents(
    tmp_path: Path,
) -> None:
    """Subpipeline resume rejects persisted non-mapspec consumer of sibling `b` via ragged_dependents."""
    failing = {"flag": True}

    @pipefunc(output_name=("v", "b"), mapspec="chunks[i, j*] -> v[i, j*, p], b[i, j*, p]")
    def make_vb(chunks: int) -> tuple[np.ndarray, np.ndarray]:
        if failing["flag"]:
            msg = f"fail {chunks}"
            raise RuntimeError(msg)
        return np.array([chunks, 2 * chunks]), np.array([chunks + 1, chunks + 2])

    @pipefunc(output_name="c_whole")
    def consume_b_whole(b: RaggedArray) -> int:
        return int(sum(int(np.sum(row)) for row in b.to_list()))

    pipeline = Pipeline([make_vb, consume_b_whole])
    inputs = {"chunks": RaggedArray.from_lists([[10], [20]])}
    int_shapes: dict[str, Any] = {"v": "?", "b": 2}
    rf = tmp_path / "non_mapspec"

    res1 = pipeline.map(
        inputs,
        run_folder=rf,
        internal_shapes=int_shapes,
        storage="file_array",
        error_handling="continue",
        parallel=False,
    )
    assert isinstance(res1["c_whole"].output, PropagatedErrorSnapshot)
    ri1 = RunInfo.load(rf)
    assert ri1.resolved_shapes["v"] == (2, "?")
    assert ri1.ragged_dependents["b"] == ("c_whole",)

    before = _snapshot_disk_tree(rf)
    failing["flag"] = False
    sub = pipeline.subpipeline(output_names={"v", "b"})

    for resume_validation in ("auto", "skip"):
        with pytest.raises(
            ValueError,
            match=(
                r"'v'.*unresolved dynamic shape.*co-produced sibling 'b'"
                r".*'c_whole'.*persisted results"
            ),
        ):
            pipeline.map(
                inputs,
                run_folder=rf,
                output_names=["v", "b"],
                internal_shapes=int_shapes,
                storage="file_array",
                error_handling="continue",
                resume=True,
                resume_validation=resume_validation,  # type: ignore[arg-type]
                parallel=False,
            )
        assert _snapshot_disk_tree(rf) == before

        with pytest.raises(
            ValueError,
            match=(
                r"'v'.*unresolved dynamic shape.*co-produced sibling 'b'"
                r".*'c_whole'.*persisted results"
            ),
        ):
            sub.map(
                inputs,
                run_folder=rf,
                internal_shapes=int_shapes,
                storage="file_array",
                error_handling="continue",
                resume=True,
                resume_validation=resume_validation,  # type: ignore[arg-type]
                parallel=False,
            )
        assert _snapshot_disk_tree(rf) == before

    # Mixed ragged+regular producer tracks regular sibling dependents in ragged_dependents
    @pipefunc(output_name=("rows", "reg"), mapspec="x[i] -> rows[i, j*], reg[i]")
    def split_and_tag(x: int) -> tuple[list[int], int]:
        return [x, x + 1], x * 10

    @pipefunc(output_name="reg_sum")
    def sum_reg(reg: np.ndarray) -> int:
        return int(np.sum(reg))

    rf_mixed = tmp_path / "mixed"
    Pipeline([split_and_tag, sum_reg]).map(
        {"x": [1, 2]},
        run_folder=rf_mixed,
        storage="file_array",
        parallel=False,
    )
    assert RunInfo.load(rf_mixed).ragged_dependents["reg"] == ("reg_sum",)


@pytest.mark.parametrize("storage", ["file_array", "dict", "zarr_file_array"])
def test_r6_single_step_multi_output_recovery_without_consumer_succeeds(
    tmp_path: Path,
    storage: str,
) -> None:
    """With no consumer of `b`, resuming after all-error Run 1 recovers both `v` and `b`."""
    if storage == "zarr_file_array" and not has_zarr:
        pytest.skip("zarr not installed")

    failing = {"flag": True}

    @pipefunc(output_name=("v", "b"), mapspec="chunks[i, j*] -> v[i, j*, p], b[i, j*, p]")
    def make_vb(chunks: int) -> tuple[np.ndarray, np.ndarray]:
        if failing["flag"]:
            msg = f"fail {chunks}"
            raise RuntimeError(msg)
        return np.array([chunks, 2 * chunks]), np.array([chunks + 1, chunks + 2])

    pipeline = Pipeline([make_vb])
    inputs = {"chunks": RaggedArray.from_lists([[10], [20]])}
    int_shapes: dict[str, Any] = {"v": "?", "b": 2}
    map_kw: dict[str, Any] = {
        "internal_shapes": int_shapes,
        "storage": storage,
        "persist_memory": (storage == "dict"),
        "error_handling": "continue",
        "parallel": False,
    }

    res1 = pipeline.map(inputs, run_folder=tmp_path, **map_kw)
    assert RunInfo.load(tmp_path).resolved_shapes["v"] == (2, "?")
    assert all(isinstance(x, ErrorSnapshot) for x in res1["b"].output[0, 0])
    assert all(isinstance(x, ErrorSnapshot) for x in res1["b"].output[1, 0])

    failing["flag"] = False
    res2 = pipeline.map(inputs, run_folder=tmp_path, resume=True, **map_kw)
    assert RunInfo.load(tmp_path).resolved_shapes["v"] == (2, 2)
    assert res2["v"].output.to_list() == [[[10, 20]], [[20, 40]]]
    assert res2["b"].output.to_list() == [[[11, 12]], [[21, 22]]]
    loaded_v, loaded_b = load_outputs("v", "b", run_folder=tmp_path)
    assert loaded_v.to_list() == [[[10, 20]], [[20, 40]]]
    assert loaded_b.to_list() == [[[11, 12]], [[21, 22]]]


@pytest.mark.parametrize("storage", ["file_array", "dict", "zarr_file_array"])
def test_r6_safe_empty_row_sibling_consumer_succeeds_across_storages(
    tmp_path: Path,
    storage: str,
) -> None:
    """Empty-row Run 1 writes 0 slots to `b`, so resuming i=1 still succeeds across storages."""
    if storage == "zarr_file_array" and not has_zarr:
        pytest.skip("zarr not installed")

    @pipefunc(output_name=("v", "b"), mapspec="chunks[i, j*] -> v[i, j*, p], b[i, j*, p]")
    def make_vb(chunks: int) -> tuple[np.ndarray, np.ndarray]:
        return np.array([chunks, 2 * chunks]), np.array([chunks + 1, chunks + 2])

    @pipefunc(output_name="c", mapspec="b[i, :, :] -> c[i]")
    def consume_b(b: np.ndarray) -> int:
        return int(b.shape[0])

    pipeline = Pipeline([make_vb, consume_b])
    inputs = {"chunks": RaggedArray.from_lists([[], [10]])}
    int_shapes: dict[str, Any] = {"v": "?", "b": 2}
    map_kw: dict[str, Any] = {
        "internal_shapes": int_shapes,
        "storage": storage,
        "persist_memory": (storage == "dict"),
        "parallel": False,
    }

    res1 = pipeline.map(inputs, run_folder=tmp_path, fixed_indices={"i": 0}, **map_kw)
    assert res1["c"].output[0] == 0
    assert RunInfo.load(tmp_path).resolved_shapes["v"] == (1, "?")

    res2 = pipeline.map(inputs, run_folder=tmp_path, resume=True, fixed_indices={"i": 1}, **map_kw)
    assert RunInfo.load(tmp_path).resolved_shapes["v"] == (1, 2)
    assert res2["v"].output[1].tolist() == [[10, 20]]
    assert res2["b"].output[1].tolist() == [[11, 12]]
    assert res2["c"].output[1] == 1


# ---------------------------------------------------------------------------
# Stage 2 cross-family review regression tests (Fixes #1-#15 + Polish N2/N5/N6/N7)
# ---------------------------------------------------------------------------


def test_s2_fix1_non_ragged_dataframe_no_coords_and_ragged_root_reducer() -> None:
    """Non-ragged coord-free datasets keep 1-row DataFrame while ragged-root reducers expand."""

    @pipefunc(output_name="x", mapspec="... -> x[i]", internal_shape=(3,))
    def make_vec() -> np.ndarray:
        return np.array([10, 20, 30])

    @pipefunc(output_name="y", mapspec="x[i] -> y[i]")
    def double_vec(x: int) -> int:
        return x * 2

    p_single = Pipeline([make_vec])
    df_single = p_single.map({}, parallel=False).to_dataframe()
    assert len(df_single) == 1
    assert np.array_equal(df_single["x"].iloc[0], np.array([10, 20, 30]))

    p_reg = Pipeline([make_vec, double_vec])
    res_reg = p_reg.map({}, parallel=False)
    df_leaf = res_reg.to_dataframe(load_intermediate=False)
    assert len(df_leaf) == 1
    assert np.array_equal(df_leaf["y"].iloc[0], np.array([20, 40, 60]))

    # Ragged-root reducer with RaggedArray input still expands to N rows
    @pipefunc(output_name="sums", mapspec="chunks[i, :] -> sums[i]")
    def sum_row(chunks: np.ndarray) -> int:
        return int(np.sum(chunks))

    p_rag = Pipeline([sum_row])
    res_rag = p_rag.map(
        {"chunks": RaggedArray.from_lists([[1, 2], [], [3, 4, 5]])},
        parallel=False,
    )
    ds_rag = res_rag.to_xarray(load_intermediate=False)
    assert ds_rag.coords["i"].to_numpy().tolist() == [0, 1, 2]
    df_rag = res_rag.to_dataframe(load_intermediate=False)
    assert len(df_rag) == 3
    assert df_rag["sums"].tolist() == [3, 0, 12]


def test_s2_fix2_run_info_regular_no_ragged_keys_and_load_no_rewrite(tmp_path: Path) -> None:
    """Regular run_info.json omits ragged keys and RunInfo.load() does not rewrite it."""

    @pipefunc(output_name="y", mapspec="x[i] -> y[i]")
    def inc(x: int) -> int:
        return x + 1

    pipeline = Pipeline([inc])
    pipeline.map({"x": [1, 2, 3]}, run_folder=tmp_path, parallel=False)

    info_path = tmp_path / "run_info.json"
    raw_before = info_path.read_text()
    data = json.loads(raw_before)
    assert "ragged_layouts" not in data
    assert "ragged_dependents" not in data

    mtime_before = info_path.stat().st_mtime_ns
    loaded = RunInfo.load(tmp_path)
    assert loaded.ragged_layouts == {}
    assert loaded.ragged_dependents == {}
    assert info_path.read_text() == raw_before
    assert info_path.stat().st_mtime_ns == mtime_before


def test_s2_fix3_atomic_writes_ragged_offsets_and_run_info(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-write failures preserve existing ragged_offsets.npz and run_info.json with no temp leaks."""
    from pipefunc.map._ragged_io import load_ragged_offsets, save_ragged_offsets

    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        return doc.split()

    pipeline = Pipeline([split])
    pipeline.map(
        {"doc": ["a b", "c"]},
        run_folder=tmp_path,
        storage="file_array",
        parallel=False,
    )

    offsets_path = tmp_path / "ragged_offsets.npz"
    info_path = tmp_path / "run_info.json"
    orig_offsets = load_ragged_offsets(offsets_path)
    orig_info_text = info_path.read_text()
    loaded_info = RunInfo.load(tmp_path)

    def fail_savez(*_args: Any, **_kwargs: Any) -> None:
        msg = "simulated disk failure during savez"
        raise OSError(msg)

    monkeypatch.setattr(np, "savez", fail_savez)
    with pytest.raises(OSError, match="simulated disk failure during savez"):
        save_ragged_offsets(loaded_info.ragged_layouts, offsets_path)

    # Original offsets file intact and no stray temp files
    reloaded_offsets = load_ragged_offsets(offsets_path)
    assert np.array_equal(reloaded_offsets["chunks"], orig_offsets["chunks"])
    assert not list(tmp_path.glob(".ragged_offsets.*"))

    monkeypatch.undo()

    def fail_json_dump(*_args: Any, **_kwargs: Any) -> None:
        msg = "simulated disk failure during json.dump"
        raise OSError(msg)

    monkeypatch.setattr(json, "dump", fail_json_dump)
    with pytest.raises(OSError, match="simulated disk failure during json.dump"):
        loaded_info.dump()

    assert info_path.read_text() == orig_info_text
    assert RunInfo.load(tmp_path).ragged_layouts == loaded_info.ragged_layouts
    assert not list(tmp_path.glob(".run_info.*"))


def test_s2_fix4_resume_detects_staged_downstream_producer_bundles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resume must fail fast if a downstream ragged producer staged bundles from an unresolved ? upstream."""
    import pipefunc.map._run_ragged as run_ragged

    phase = {"n": 1}

    @pipefunc(output_name="v", mapspec="chunks[i, j*] -> v[i, j*, p]", internal_shape="?")
    def produce_v(chunks: int) -> np.ndarray:
        if phase["n"] == 1:
            msg = f"fail v on {chunks}"
            raise ValueError(msg)
        return np.array([chunks, chunks + 1])

    @pipefunc(output_name="rows", mapspec="v[i, :, :] -> rows[i, k*]")
    def produce_rows(v: np.ndarray) -> list[int]:
        return [int(v.size)]

    orig_stage = run_ragged.stage_producer_parent

    def abort_on_parent_1(
        staging_dir: Path,
        parent_idx: int,
        ragged_rows: dict[str, tuple[list[Any], bool]],
        regular_vals: dict[str, Any],
    ) -> None:
        if parent_idx == 1:
            msg = "simulated crash mid-staging"
            raise RuntimeError(msg)
        orig_stage(staging_dir, parent_idx, ragged_rows, regular_vals)

    monkeypatch.setattr(run_ragged, "stage_producer_parent", abort_on_parent_1)

    pipeline = Pipeline([produce_v, produce_rows])
    inputs = {"chunks": RaggedArray.from_lists([[1], []])}
    with pytest.raises(RuntimeError, match="simulated crash mid-staging"):
        pipeline.map(
            inputs,
            run_folder=tmp_path,
            storage="file_array",
            return_results=False,
            error_handling="continue",
            parallel=False,
        )

    staging_dir = ragged_staging_dir(tmp_path, ("rows",))
    assert (staging_dir / "0.cloudpickle").exists()

    monkeypatch.undo()
    phase["n"] = 2
    with pytest.raises(ValueError, match="already has persisted results"):
        pipeline.map(
            inputs,
            run_folder=tmp_path,
            storage="file_array",
            return_results=False,
            error_handling="continue",
            resume=True,
            parallel=False,
        )


def test_s2_fix4_n7_already_complete_cleans_leftover_staging(tmp_path: Path) -> None:
    """Completed ragged producer resume cleans up leftover staging directories."""

    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        return doc.split()

    pipeline = Pipeline([split])
    inputs = {"doc": ["a b", "c"]}
    pipeline.map(
        inputs,
        run_folder=tmp_path,
        storage="file_array",
        return_results=False,
        parallel=False,
    )

    staging_dir = ragged_staging_dir(tmp_path, ("chunks",))
    stage_producer_parent(staging_dir, 0, {"chunks": (["a", "b"], False)}, {})
    assert staging_dir.exists()

    res = pipeline.map(
        inputs,
        run_folder=tmp_path,
        storage="file_array",
        return_results=True,
        resume=True,
        parallel=False,
    )
    assert res["chunks"].output.to_list() == [["a", "b"], ["c"]]
    assert not staging_dir.exists()


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("return_results", [True, False])
def test_s2_fix5_slurm_routed_chunk_order_sync_and_async(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    return_results: bool,
) -> None:
    """Slurm error-routing placing local error index 1 before valid index 0 preserves CSR order."""
    import asyncio

    import pipefunc.map._run as run_mod

    monkeypatch.setattr(run_mod, "should_filter_error_indices", lambda _ex, eh: eh == "continue")

    @pipefunc(output_name="prep", mapspec="x[i] -> prep[i]")
    def prep(x: int) -> int:
        if x < 0:
            msg = f"bad x={x}"
            raise ValueError(msg)
        return x

    @pipefunc(output_name="a", mapspec="prep[i] -> a[i, j*]")
    def expand(prep: int) -> list[int]:
        return [prep * 10 + k for k in range(3)]

    pipeline = Pipeline([prep, expand])
    storage = "dict" if return_results else "file_array"
    run_folder = tmp_path / f"{mode}_{return_results}"

    with ThreadPoolExecutor(max_workers=2) as executor:
        if mode == "sync":
            res = pipeline.map(
                {"x": [1, -1]},
                run_folder=run_folder,
                storage=storage,
                executor=executor,
                return_results=return_results,
                error_handling="continue",
            )
        else:

            async def _run_async() -> Any:
                runner = pipeline.map_async(
                    {"x": [1, -1]},
                    run_folder=run_folder,
                    storage=storage,
                    executor=executor,
                    return_results=return_results,
                    error_handling="continue",
                )
                return await runner.task

            res = asyncio.run(_run_async())

    a_out = res["a"].output if return_results else load_outputs("a", run_folder=run_folder)
    assert isinstance(a_out, RaggedArray)
    assert a_out.offsets.tolist() == [0, 3, 4]
    assert a_out.layout.error_parents == (1,)
    assert a_out[0].tolist() == [10, 11, 12]
    assert isinstance(a_out[1], PropagatedErrorSnapshot)


def test_s2_fix6_deferred_zarr_error_overwrites_stale_sibling(tmp_path: Path) -> None:
    """Deferred Zarr error write must overwrite stale successful sibling slot on resume."""
    pytest.importorskip("zarr")

    phase = {"n": 1}

    def picker(result: int, name: str) -> np.ndarray:
        if phase["n"] == 1:
            if name == "v":
                msg = "v fails in run 1"
                raise ValueError(msg)
            return np.array([result, result + 1])
        if name == "v":
            return np.array([result, result * 2])
        msg = "b fails in run 2"
        raise RuntimeError(msg)

    @pipefunc(
        output_name=("v", "b"),
        mapspec="chunks[i, j*] -> v[i, j*, p], b[i, j*, p]",
        output_picker=picker,
    )
    def produce_vb(chunks: int) -> int:
        return chunks

    pipeline = Pipeline([produce_vb])
    inputs = {"chunks": RaggedArray.from_lists([[5]])}
    int_shapes: dict[str, Any] = {"v": "?", "b": 2}

    res1 = pipeline.map(
        inputs,
        run_folder=tmp_path,
        internal_shapes=int_shapes,
        storage="zarr_file_array",
        error_handling="continue",
        parallel=False,
    )
    assert isinstance(res1["v"].output[0, 0, 0], ErrorSnapshot)
    assert res1["b"].output[0].tolist() == [[5, 6]]

    phase["n"] = 2
    res2 = pipeline.map(
        inputs,
        run_folder=tmp_path,
        internal_shapes=int_shapes,
        storage="zarr_file_array",
        error_handling="continue",
        resume=True,
        parallel=False,
    )
    assert res2["v"].output[0].tolist() == [[5, 10]]
    assert all(isinstance(x, ErrorSnapshot) for x in res2["b"].output[0, 0])

    b_loaded = load_outputs("b", run_folder=tmp_path)
    assert isinstance(b_loaded, RaggedArray)
    assert all(isinstance(x, ErrorSnapshot) for x in b_loaded[0, 0])


def test_s2_fix7_producer_cache_respects_swapped_output_picker() -> None:
    """Swapping output_picker via Pipeline.replace replays cached raw output through new picker."""
    calls = {"n": 0}

    @pipefunc(
        output_name=("a", "b"),
        mapspec="x[i] -> a[i, j*], b[i, j*]",
        cache=True,
        output_picker=lambda r, n: r[0] if n == "a" else r[1],
    )
    def make_pair(x: int) -> tuple[list[int], list[int]]:
        calls["n"] += 1
        return ([x + 1], [x + 2])

    pipeline = Pipeline([make_pair], cache_type="simple")
    res1 = pipeline.map({"x": [0]}, parallel=False, storage="dict")
    assert calls["n"] == 1
    assert res1["a"].output.to_list() == [[1]]
    assert res1["b"].output.to_list() == [[2]]

    swapped = make_pair.copy(output_picker=lambda r, n: r[1] if n == "a" else r[0])
    pipeline.replace(swapped)

    res2 = pipeline.map({"x": [0]}, parallel=False, storage="dict")
    assert calls["n"] == 1
    assert res2["a"].output.to_list() == [[2]]
    assert res2["b"].output.to_list() == [[1]]


def test_s2_fix8_integer_ragged_index_transpose_and_to_awkward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Integer ragged indexing transposes surviving extra axes and to_awkward guards fast path."""

    @pipefunc(output_name="a", mapspec="x[i] -> a[i, j*]")
    def split_x(x: int) -> list[int]:
        return list(range(1, x + 1))

    @pipefunc(
        output_name="v",
        mapspec="a[i, j*], w[k] -> v[i, j*, d, k]",
        internal_shape=(3,),
    )
    def make_v(a: int, w: int) -> np.ndarray:
        return np.array([a * 100 + w * 10 + d for d in range(3)])

    pipeline = Pipeline([split_x, make_v])
    res = pipeline.map({"x": [2, 1], "w": [1, 2]}, parallel=False)
    v = res["v"].output
    assert isinstance(v, RaggedArray)
    assert v.logical_axes == ("i", "j", "d", "k")
    assert v.extra_axes == ("k", "d")

    row0 = v[0, :, :, :]
    assert row0.shape == (2, 3, 2)
    elem00 = v[0, 0, :, :]
    assert elem00.shape == (3, 2)
    assert np.array_equal(elem00, row0[0])
    assert np.array_equal(v[0, 0, 1, :], row0[0, 1, :])
    assert np.array_equal(v[0, 0, :, 1], row0[0, :, 1])
    assert v[0, 0, 2, 1] == row0[0, 2, 1]

    # Verify to_awkward fast-path guards with a lightweight fake awkward module
    calls: list[tuple[str, Any]] = []

    class _FakeAK(types.ModuleType):
        class contents:  # noqa: N801
            @staticmethod
            def NumpyArray(arr: Any) -> tuple[str, Any]:  # noqa: N802
                return ("NumpyArray", arr)

            @staticmethod
            def ListOffsetArray(offsets: Any, content: Any) -> tuple[str, Any, Any]:  # noqa: N802
                return ("ListOffsetArray", offsets, content)

        class index:  # noqa: N801
            @staticmethod
            def Index64(arr: Any) -> tuple[str, Any]:  # noqa: N802
                return ("Index64", arr)

        @staticmethod
        def from_numpy(arr: Any) -> types.SimpleNamespace:
            return types.SimpleNamespace(layout=("NumpyArray", arr))

        @staticmethod
        def Array(obj: Any) -> tuple[str, Any]:  # noqa: N802
            kind = "fast" if isinstance(obj, tuple) and obj[0] == "ListOffsetArray" else "list"
            calls.append((kind, obj))
            return (kind, obj)

    import importlib.machinery

    fake_ak = _FakeAK("awkward")
    fake_ak.__spec__ = importlib.machinery.ModuleSpec("awkward", loader=None)
    monkeypatch.setitem(sys.modules, "awkward", fake_ak)

    # 1. Standard 1-parent matching-order unmasked -> takes ListOffsetArray fast path
    simple = RaggedArray.from_lists([[1, 2], [3]]).astype(np.int64)
    kind_simple, _ = simple.to_awkward()
    assert kind_simple == "fast"

    # 2. Reordered extra axes -> must NOT take ListOffsetArray fast path; preserves logical shape
    kind_reordered, payload_reordered = v.to_awkward()
    assert kind_reordered == "list"
    assert payload_reordered == v.to_list()

    # 3. Masked flat_data -> must NOT strip mask via np.ma.getdata; preserves None
    masked_flat = np.ma.masked_array([10, 999, 30], mask=[False, True, False], dtype=np.int64)
    masked_ra = RaggedArray(masked_flat, RaggedLayout.from_lengths(("i",), (2,), "j", [2, 1]))
    kind_masked, payload_masked = masked_ra.to_awkward()
    assert kind_masked == "list"
    assert payload_masked == [[10, None], [30]]


def test_s2_fix9_type_cast_heterogeneous_tuple_vs_homogeneous() -> None:
    """Heterogeneous tuple annotations stay object dtype while homogeneous ones still cast."""

    @pipefunc(output_name="het", mapspec="x[i] -> het[i, j*]")
    def make_het(x: int) -> tuple[int, float]:
        return (x, x + 0.5)

    @pipefunc(output_name="hom_var", mapspec="x[i] -> hom_var[i, j*]")
    def make_hom_var(x: int) -> tuple[int, ...]:
        return (x, x + 1)

    @pipefunc(output_name="hom_fix", mapspec="x[i] -> hom_fix[i, j*]")
    def make_hom_fix(x: int) -> tuple[int, int]:
        return (x, x + 1)

    @pipefunc(output_name="lst", mapspec="x[i] -> lst[i, j*]")
    def make_lst(x: int) -> list[float]:
        return [float(x), x + 0.25]

    pipeline = Pipeline([make_het, make_hom_var, make_hom_fix, make_lst])
    res = pipeline.map({"x": [1, 2]}, parallel=False)
    casted = res.type_cast()

    assert casted["het"].output.dtype == object
    assert casted["het"].output.to_list() == [[1, 1.5], [2, 2.5]]
    assert np.issubdtype(casted["hom_var"].output.dtype, np.integer)
    assert np.issubdtype(casted["hom_fix"].output.dtype, np.integer)
    assert np.issubdtype(casted["lst"].output.dtype, np.floating)

    ds = res.to_xarray()
    assert ds["het"].to_numpy().tolist() == [1, 1.5, 2, 2.5]
    df = res.to_dataframe()
    assert df["het"].tolist() == [1, 1.5, 2, 2.5]


def test_s2_fix10_xarray_isel_dataframe_alignment() -> None:
    """xarray_dataset_to_dataframe preserves exact parent alignment after ds.isel(...) slicing."""
    from pipefunc.map.xarray import xarray_dataset_to_dataframe

    @pipefunc(output_name="emb", mapspec="doc[i] -> emb[i, j*]")
    def split_doc(doc: str) -> list[str]:
        return doc.split()

    @pipefunc(output_name="summary", mapspec="emb[i, :] -> summary[i]")
    def summarize(emb: np.ndarray) -> str:
        return f"n={len(emb)}:{'|'.join(emb)}"

    pipeline = Pipeline([split_doc, summarize])
    res = pipeline.map({"doc": ["alpha", "beta gamma"]}, parallel=False)
    ds = res.to_xarray()

    # Reversed ragged positions [1, 0] -> emb[1]="beta" (parent 1) paired with summary[1], emb[0]="alpha" with summary[0]
    df_rev = xarray_dataset_to_dataframe(ds.isel({"i:j*": [1, 0]}))
    assert not any(c.startswith("__pipefunc_pos_") for c in df_rev.columns)
    by_emb = dict(zip(df_rev["emb"], zip(df_rev["doc"], df_rev["summary"], df_rev["j"])))
    assert by_emb["alpha"] == ("alpha", "n=1:alpha", 0)
    assert by_emb["beta"] == ("beta gamma", "n=2:beta|gamma", 0)

    # Shortened ragged positions [0] -> only parent 0 ragged element paired with parent 0 summary; parent 1 summary still aligned
    df_short = xarray_dataset_to_dataframe(ds.isel({"i:j*": [0]}))
    assert not any(c.startswith("__pipefunc_pos_") for c in df_short.columns)
    row_alpha = df_short[df_short["emb"] == "alpha"].iloc[0]
    assert row_alpha["doc"] == "alpha"
    assert row_alpha["summary"] == "n=1:alpha"
    assert row_alpha["j"] == 0

    # Reversed regular parent axis i=[1, 0]
    df_rev_i = xarray_dataset_to_dataframe(ds.isel({"i": [1, 0]}))
    assert not any(c.startswith("__pipefunc_pos_") for c in df_rev_i.columns)
    for _, row in df_rev_i.iterrows():
        expected_doc = "alpha" if row["emb"] == "alpha" else "beta gamma"
        expected_sum = "n=1:alpha" if row["emb"] == "alpha" else "n=2:beta|gamma"
        assert row["doc"] == expected_doc
        assert row["summary"] == expected_sum

    # Scalar isel drops ragged dim -> still drops internal pos coords cleanly
    df_scalar = xarray_dataset_to_dataframe(ds.isel({"i:j*": 0}))
    assert not any(c.startswith("__pipefunc_pos_") for c in df_scalar.columns)


def test_s2_fix11_nested_pipefunc_preserves_ragged_axes() -> None:
    """NestedPipeFunc._combine_mapspecs preserves * ragged markers and executes end-to-end."""
    from pipefunc import NestedPipeFunc

    @pipefunc(output_name="a", mapspec="x[i] -> a[i, j*]")
    def prod(x: int) -> list[int]:
        return list(range(1, x + 1))

    @pipefunc(output_name="b", mapspec="a[i, j*] -> b[i, j*]")
    def step1(a: int) -> int:
        return a * 10

    @pipefunc(output_name="c", mapspec="b[i, j*] -> c[i, j*]")
    def step2(b: int) -> int:
        return b + 1

    # 1. pipeline.nest_funcs keeping single leaf output
    pipeline = Pipeline([prod, step1, step2])
    nf = pipeline.nest_funcs({"b", "c"}, new_output_name="c")
    assert str(nf.mapspec) == "a[i, j*] -> c[i, j*]"
    res = pipeline.map({"x": [2, 0, 3]}, parallel=False)
    assert res["c"].output.to_list() == [[11, 21], [], [11, 21, 31]]

    # 2. Direct NestedPipeFunc keeping both outputs
    nf_both = NestedPipeFunc([step1, step2])
    assert str(nf_both.mapspec) == "a[i, j*] -> b[i, j*], c[i, j*]"
    res_both = Pipeline([prod, nf_both]).map({"x": [2, 1]}, parallel=False)
    assert res_both["b"].output.to_list() == [[10, 20], [10]]
    assert res_both["c"].output.to_list() == [[11, 21], [11]]

    # 3. Mixing regular and ragged mapspecs with same axis names is rejected
    @pipefunc(output_name="reg", mapspec="r[i, j] -> reg[i, j]")
    def reg_fn(r: int) -> int:
        return r

    with pytest.raises(ValueError, match="different ragged mappings"):
        NestedPipeFunc([step1, reg_fn])


def test_s2_fix12_add_mapspec_axis_ragged_pipeline() -> None:
    """Pipeline.add_mapspec_axis inserts new parent axis before j* and before ragged : slices."""

    @pipefunc(output_name="a", mapspec="x[i] -> a[i, j*]")
    def prod(x: int) -> list[int]:
        return list(range(1, x + 1))

    @pipefunc(output_name="b", mapspec="a[i, j*] -> b[i, j*]")
    def cons(a: int) -> int:
        return a * 2

    @pipefunc(output_name="s", mapspec="b[i, :] -> s[i]")
    def red(b: np.ndarray) -> int:
        return int(np.sum(b))

    pipeline = Pipeline([prod, cons, red])
    pipeline.add_mapspec_axis("x", axis="k")

    assert str(pipeline["a"].mapspec) == "x[i, k] -> a[i, k, j*]"
    assert str(pipeline["b"].mapspec) == "a[i, k, j*] -> b[i, k, j*]"
    assert str(pipeline["s"].mapspec) == "b[i, k, :] -> s[i, k]"

    res = pipeline.map({"x": np.array([[1, 2], [3, 0]])}, parallel=False)
    assert res["a"].output.to_list() == [[[1], [1, 2]], [[1, 2, 3], []]]
    assert res["b"].output.to_list() == [[[2], [2, 4]], [[2, 4, 6], []]]
    assert res["s"].output.tolist() == [[2, 6], [12, 0]]


def test_s2_fix13_subpipeline_leading_broadcast_axis_and_parent_slice_rejection() -> None:
    """subpipeline cut at ragged intermediate with leading broadcast axis runs cleanly."""

    @pipefunc(output_name="a", mapspec="x[i] -> a[i, j*]")
    def prod(x: int) -> list[int]:
        return list(range(1, x + 1))

    @pipefunc(output_name="resp", mapspec="p[k], a[i, j*] -> resp[k, i, j*]")
    def broadcast_step(p: int, a: int) -> int:
        return p * 10 + a

    @pipefunc(output_name="out", mapspec="resp[:, i, j*] -> out[i, j*]")
    def combine_k(resp: np.ndarray) -> int:
        return int(np.sum(resp))

    full = Pipeline([prod, broadcast_step, combine_k])
    full_res = full.map({"x": [2, 0, 1], "p": [1, 2, 3]}, parallel=False)

    sub = full.subpipeline(inputs={"resp"}, output_names={"out"})
    sub_res = sub.map({"resp": full_res["resp"].output}, parallel=False)
    assert sub_res["out"].output.to_list() == full_res["out"].output.to_list()
    assert sub_res["out"].output.to_list() == [[63, 66], [], [63]]

    # Slicing an actual parent axis of a RaggedArray root must still raise ValueError
    ra_two_parents = RaggedArray.from_nested(
        [[[1, 2], [3]], [[4], [5, 6]]],
        parent_axes=("k", "i"),
        ragged_axis="j",
    )
    with pytest.raises(ValueError, match="Column slicing across ragged axis"):
        sub.map({"resp": ra_two_parents}, parallel=False)


def test_s2_fix14_pydantic_model_root_ragged_input() -> None:
    """Pipeline.pydantic_model() accepts nested lists and RaggedArray without np.asarray."""
    pydantic = pytest.importorskip("pydantic")

    @pipefunc(output_name="b", mapspec="a[i, j*] -> b[i, j*]")
    def double(a: int) -> int:
        return a * 2

    pipeline = Pipeline([double])
    Model = pipeline.pydantic_model()  # noqa: N806

    m_list = Model(a=[[1, 2], [], [3]])
    assert m_list.model_dump_json() == '{"a":[[1,2],[],[3]]}'
    assert pipeline.map(m_list, parallel=False)["b"].output.to_list() == [[2, 4], [], [6]]

    ra = RaggedArray.from_lists([[1, 2], [], [3]])
    m_ra = Model(a=ra)
    assert isinstance(m_ra.a, RaggedArray)
    assert m_ra.model_dump_json() == '{"a":[[1,2],[],[3]]}'
    assert pipeline.map(m_ra, parallel=False)["b"].output.to_list() == [[2, 4], [], [6]]

    with pytest.raises(pydantic.ValidationError):
        Model(a=[["not-an-int"], [3]])

    schema = Model.model_json_schema()
    assert "a" in schema["properties"]


def test_s2_fix15_slurm_callable_resources_and_large_ragged_input_to_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slurm callable resources and large-input FileValue spilling work for ragged steps."""
    import functools

    import pipefunc.map._run_info as run_info_mod
    from pipefunc.helpers import FileValue
    from pipefunc.map._adaptive_scheduler_slurm_executor import _resources_from_process_index
    from pipefunc.map._run import _run_iteration_and_process
    from pipefunc.map._run_ragged import (
        _RaggedSelectionPlan,
        _run_ragged_consumer_iteration,
        _run_ragged_producer_iteration,
    )
    from pipefunc.resources import Resources

    # 1. Callable resources on ragged producer, consumer, and reducer process_index partials
    @pipefunc(
        output_name="chunks",
        mapspec="x[i] -> chunks[i, j*]",
        resources=lambda kw: Resources(cpus=kw["x"]),
        resources_scope="element",
    )
    def prod(x: int) -> list[int]:
        return list(range(x))

    @pipefunc(
        output_name="emb",
        mapspec="chunks[i, j*] -> emb[i, j*]",
        resources=lambda kw: Resources(cpus=kw["chunks"] + 1),
        resources_scope="element",
    )
    def cons(chunks: int) -> int:
        return chunks * 2

    @pipefunc(
        output_name="total",
        mapspec="emb[i, :] -> total[i]",
        resources=lambda kw: Resources(cpus=len(kw["emb"]) + 1),
        resources_scope="element",
    )
    def red(emb: np.ndarray) -> int:
        return int(np.sum(emb))

    pipeline = Pipeline([prod, cons, red])
    res = pipeline.map({"x": [2, 3]}, parallel=False)
    chunks_ra = res["chunks"].output
    emb_ra = res["emb"].output

    assert prod.mapspec is not None
    assert cons.mapspec is not None
    assert red.mapspec is not None
    from pipefunc.map._mapspec import analyze_ragged_mapspecs

    rmeta = analyze_ragged_mapspecs(pipeline.mapspecs())

    # Producer partial
    prod_plan = _RaggedSelectionPlan(
        mode="producer",
        mapspec=prod.mapspec,
        in_ragged_layouts={},
        in_ragged_meta={},
        external_axes=("i",),
        external_shape=(2,),
    )
    prod_partial: Any = functools.partial(
        _run_ragged_producer_iteration,
        func=prod,
        kwargs={"x": np.array([2, 3])},
        select_plan=prod_plan,
        staging_dir=None,
        error_handling="raise",
    )
    assert _resources_from_process_index(prod_partial, 0) == Resources(cpus=2)
    assert _resources_from_process_index(prod_partial, 1) == Resources(cpus=3)

    # Consumer partial
    cons_plan = _RaggedSelectionPlan(
        mode="consumer",
        mapspec=cons.mapspec,
        in_ragged_layouts={"chunks": chunks_ra.layout},
        in_ragged_meta=rmeta,
        external_axes=(),
        external_shape=(chunks_ra.total,),
        out_layout=chunks_ra.layout,
        extra_external_axes=(),
    )
    cons_partial: Any = functools.partial(
        _run_ragged_consumer_iteration,
        func=cons,
        kwargs={"chunks": chunks_ra},
        select_plan=cons_plan,
        arrays=[],
        error_handling="raise",
    )
    # chunks_ra flat values are [0, 1, 0, 1, 2] -> cpus = chunks + 1
    assert _resources_from_process_index(cons_partial, 1) == Resources(cpus=2)
    assert _resources_from_process_index(cons_partial, 4) == Resources(cpus=3)

    # Reducer partial
    red_plan = _RaggedSelectionPlan(
        mode="reducer",
        mapspec=red.mapspec,
        in_ragged_layouts={"emb": emb_ra.layout},
        in_ragged_meta=rmeta,
        external_axes=("i",),
        external_shape=(2,),
    )
    red_partial: Any = functools.partial(
        _run_iteration_and_process,
        func=red,
        kwargs={"emb": emb_ra},
        shape=(2,),
        shape_mask=(True,),
        arrays=[],
        select_plan=red_plan,
        error_handling="raise",
    )
    assert _resources_from_process_index(red_partial, 0) == Resources(cpus=3)
    assert _resources_from_process_index(red_partial, 1) == Resources(cpus=4)

    # 2. _maybe_inputs_to_disk_for_slurm spills RaggedArray via FileValue instead of FileArray
    @pipefunc(output_name="out", mapspec="chunks[i, j*] -> out[i, j*]", resources_scope="element")
    def inc_chunk(chunks: int) -> int:
        return chunks + 1

    p_root = Pipeline([inc_chunk])
    ra_in = RaggedArray.from_lists([[1, 2], [], [3, 4, 5]])
    monkeypatch.setattr(run_info_mod, "_MAX_SIZE_BYTES_INPUT", 1)
    monkeypatch.setattr(run_info_mod, "is_slurm_executor", lambda _ex: True)
    spilled: dict[str, Any] = {"chunks": ra_in}
    with pytest.warns(UserWarning, match="too large"):
        run_info_mod._maybe_inputs_to_disk_for_slurm(
            p_root,
            spilled,
            tmp_path,
            executor={"": object()},  # type: ignore[dict-item]
        )
    assert isinstance(spilled["chunks"], FileValue)
    # Must execute end-to-end when given the spilled FileValue input
    res_spilled = p_root.map(spilled, run_folder=tmp_path / "run", parallel=False)
    assert res_spilled["out"].output.to_list() == [[2, 3], [], [4, 5, 6]]


def test_s2_polish_n2_n5_n6(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Opus polish N2 (shape preservation), N5 (clear error), and N6 (reducer caching)."""
    from pipefunc.map._run_info import _update_shape_in_store

    # N2: _update_shape_in_store preserves resolved internal dims and avoids needless cache clear
    arr = DictArray(folder=None, shape=(2,), internal_shape=(3,), shape_mask=(True, False))
    _ = arr.resolved_shape  # populate cached property
    assert "resolved_shape" in arr.__dict__
    _update_shape_in_store((2, "?"), (True, False), {"v": arr}, "v")
    assert arr.internal_shape == (3,)
    assert "resolved_shape" in arr.__dict__

    # N5: Non-mapspec producer feeding j* consumer has clear actionable message
    @pipefunc(output_name="raw")
    def make_raw() -> list[list[int]]:
        return [[1, 2], [3]]

    @pipefunc(output_name="out", mapspec="raw[i, j*] -> out[i, j*]")
    def use_raw(raw: int) -> int:
        return raw + 1

    with pytest.raises(ValueError, match="producer MapSpec with at least one regular parent axis"):
        Pipeline([make_raw, use_raw])

    # N6: Reducer slicing leading parent while fixing later parent caches raw.to_array() once
    @pipefunc(output_name="y", mapspec="x[a, b] -> y[a, b, j*]")
    def expand(x: int) -> list[int]:
        return list(range(x))

    @pipefunc(output_name="s", mapspec="y[:, b, :] -> s[b]")
    def red_b(y: RaggedArray) -> int:
        return y.total

    to_array_calls = {"n": 0}
    orig_to_array = DictArray.to_array

    def spy_to_array(self: DictArray, *args: Any, **kwargs: Any) -> Any:
        to_array_calls["n"] += 1
        return orig_to_array(self, *args, **kwargs)

    monkeypatch.setattr(DictArray, "to_array", spy_to_array)
    p = Pipeline([expand, red_b])
    res = p.map({"x": np.array([[1, 2, 3, 4], [2, 1, 0, 3]])}, parallel=False, storage="dict")
    assert res["s"].output.tolist() == [3, 3, 3, 7]
    # y.to_array() is read once for the reducer plan (not 4 times for n_b=4) + once for return_results
    assert to_array_calls["n"] <= 3
