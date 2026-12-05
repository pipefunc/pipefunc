"""Core tests for first-class ragged/irregular array support (`j*` + `RaggedArray`)."""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import functools
import importlib.machinery
import importlib.util
import json
import sys
import threading
import types
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cloudpickle
import numpy as np
import pytest

from pipefunc import NestedPipeFunc, Pipeline, RaggedArray, pipefunc
from pipefunc.exceptions import PropagatedErrorSnapshot
from pipefunc.helpers import FileValue
from pipefunc.map import (
    MapSpec,
    load_all_outputs,
    load_outputs,
    run_map,
    run_map_async,
)
from pipefunc.map import (
    RaggedArray as MapRaggedArray,
)
from pipefunc.map._adaptive_scheduler_slurm_executor import _resources_from_process_index
from pipefunc.map._mapspec import _mapspec_axes_positional, analyze_ragged_mapspecs
from pipefunc.map._ragged import RaggedLayout, validate_ragged_row
from pipefunc.map._run import _run_iteration_and_process
from pipefunc.map._run_ragged import (
    _UNHASHABLE_PICKER,
    _output_picker_key,
    _RaggedSelectionPlan,
    _run_ragged_consumer_iteration,
    _run_ragged_producer_iteration,
)
from pipefunc.map._storage_array._dict import DictArray
from pipefunc.resources import Resources

if TYPE_CHECKING:
    from pathlib import Path

has_zarr = importlib.util.find_spec("zarr") is not None
has_adaptive = importlib.util.find_spec("adaptive") is not None
has_xarray = importlib.util.find_spec("xarray") is not None
has_pandas = importlib.util.find_spec("pandas") is not None

_ALL_STORAGES = [
    "dict",
    "file_array",
    "shared_memory_dict",
    *(["zarr_file_array", "zarr_memory", "zarr_shared_memory"] if has_zarr else []),
]
_DISK_STORAGES = ["file_array", *(["zarr_file_array"] if has_zarr else [])]


# ---------------------------------------------------------------------------
# Module-level picklable functions (for ProcessPoolExecutor tests) & helpers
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


@pipefunc(output_name="a", mapspec="x[i] -> a[i, j*]")
def _range_from_x(x: int) -> list[int]:
    return list(range(1, x + 1))


@pipefunc(output_name="y", mapspec="x[a, b] -> y[a, b, j*]")
def _range_2d(x: int) -> list[int]:
    return list(range(x))


@pipefunc(output_name="b", mapspec="a[i, j*] -> b[i, j*]")
def _double_a(a: int) -> int:
    return a * 2


def _make_basic_pipeline() -> Pipeline:
    return Pipeline([_split_doc, _embed_chunk, _sum_emb])


def _map_dict(pipeline: Pipeline, inputs: Any, **kw: Any) -> Any:
    return pipeline.map(inputs, parallel=False, storage="dict", **kw)


def _map_disk(
    pipeline: Pipeline,
    inputs: Any,
    run_folder: Path,
    *,
    storage: str = "file_array",
    **kw: Any,
) -> Any:
    return pipeline.map(inputs, run_folder=run_folder, parallel=False, storage=storage, **kw)


def _assert_basic_outputs(mapping: Any, docs: list[str]) -> None:
    expected_chunks = [d.split() for d in docs]
    expected_emb = [[len(w) for w in row] for row in expected_chunks]
    expected_summary = [sum(row) for row in expected_emb]
    vals = {
        k: (mapping[k].output if hasattr(mapping[k], "output") else mapping[k])
        for k in ("chunks", "emb", "summary")
    }
    assert isinstance(vals["chunks"], RaggedArray)
    assert isinstance(vals["emb"], RaggedArray)
    assert vals["chunks"].to_list() == expected_chunks
    assert vals["emb"].to_list() == expected_emb
    assert vals["summary"].tolist() == expected_summary


def _install_fake_awkward(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """Install a lightweight fake `awkward` module that records fast vs list-fallback calls."""
    calls: list[tuple[str, Any]] = []

    def _make_array(obj: Any) -> tuple[str, Any]:
        kind = "fast" if isinstance(obj, tuple) and obj[0] == "ListOffsetArray" else "list"
        calls.append((kind, obj))
        return (kind, obj)

    fake_ak: Any = types.ModuleType("awkward")
    fake_ak.contents = types.SimpleNamespace(
        NumpyArray=lambda arr: ("NumpyArray", arr),
        ListOffsetArray=lambda offsets, content: ("ListOffsetArray", offsets, content),
    )
    fake_ak.index = types.SimpleNamespace(Index64=lambda arr: ("Index64", arr))
    fake_ak.from_numpy = lambda arr: types.SimpleNamespace(layout=("NumpyArray", arr))
    fake_ak.Array = _make_array
    fake_ak.__spec__ = importlib.machinery.ModuleSpec("awkward", loader=None)
    monkeypatch.setitem(sys.modules, "awkward", fake_ak)
    orig_find = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: fake_ak.__spec__ if name == "awkward" else orig_find(name),
    )
    return calls


# ===========================================================================
# 1. Public Exports, RaggedArray / RaggedLayout API, to_awkward & type_cast
# ===========================================================================


def test_public_exports() -> None:
    assert RaggedArray is MapRaggedArray


def test_ragged_array_api_indexing_and_methods() -> None:
    ra = RaggedArray.from_lists([[10, 20], [], [30, 40, 50]])
    assert (ra.shape, ra.ndim, len(ra), ra.total) == ((3, None), 2, 3, 5)
    assert (ra.parent_shape, ra.parent_axes, ra.ragged_axis) == ((3,), ("i",), "j")
    assert ra.lengths.tolist() == [2, 0, 3]
    assert ra.offsets.tolist() == [0, 2, 2, 5]
    assert ra.error_parents == ()
    assert not ra.contains_error
    assert "RaggedArray(" in repr(ra)

    # Single-parent, tuple, negative, and slice indexing
    assert [ra[0].tolist(), ra[1].tolist(), ra[-1].tolist()] == [[10, 20], [], [30, 40, 50]]
    assert (ra[0, 1], ra[-1, -1]) == (20, 50)
    assert ra[2, 1:].tolist() == [40, 50]
    assert [row.tolist() for row in ra] == ra.to_list() == [[10, 20], [], [30, 40, 50]]

    sub = ra[1:]
    assert isinstance(sub, RaggedArray)
    assert sub.shape == (2, None)
    assert sub.to_list() == [[], [30, 40, 50]]

    first_items = ra[:, :1]
    assert isinstance(first_items, RaggedArray)
    assert first_items.to_list() == [[10], [], [30]]

    # astype & equality
    ra_int = ra.astype(np.int64)
    assert ra_int.dtype == np.int64
    assert ra_int == ra
    assert ra != RaggedArray.from_lists([[10, 99], [], [30, 40, 50]])
    assert ra != [[10, 20], [], [30, 40, 50]]

    # IndexError & TypeError cases
    bad_indices: list[tuple[Any, str]] = [
        (5, "out of bounds"),
        ((0, 5), "out of bounds"),
        ((0, 0, 0), "Too many indices"),
        ((slice(None), 0), "integer while slicing parent"),
    ]
    for bad_idx, match in bad_indices:
        with pytest.raises(IndexError, match=match):
            _ = ra[bad_idx]
    with pytest.raises(TypeError, match="Unsupported RaggedArray index type"):
        _ = ra["bad"]  # type: ignore[index]

    # RaggedLayout serialization round-trip & monotonicity validation
    layout = RaggedLayout.from_lengths(("i",), (3,), "j", np.array([2, 0, 3]))
    assert RaggedLayout.from_metadata(layout.to_metadata(), layout.offsets) == layout
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        RaggedLayout(
            parent_shape=(2,),
            offsets=np.array([0, 3, 2], dtype=np.int64),
            parent_axes=("i",),
            ragged_axis="j",
        )


def test_ragged_layout_pickle_omits_cached_parent_indices() -> None:
    layout = RaggedLayout.from_lengths(("i",), (20,), "j", [100_000] * 20)
    assert layout.total == 2_000_000
    size_before = len(cloudpickle.dumps(layout))
    # Populate the cached parent_indices array; pickling must remain compact
    assert len(layout.parent_indices) == 2_000_000
    dumped = cloudpickle.dumps(layout)
    assert size_before < 4096
    assert len(dumped) < 4096
    reloaded = cloudpickle.loads(dumped)
    assert reloaded == layout
    assert reloaded.flat_parent_for_flat(1_999_999) == 19
    assert len(reloaded.parent_indices) == 2_000_000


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

    # 2. Fake awkward verifies fast ListOffsetArray path & multi-parent fallback
    monkeypatch.setattr(builtins, "__import__", real_import)
    _install_fake_awkward(monkeypatch)

    kind_fast, payload_fast = ra.to_awkward()
    assert (kind_fast, payload_fast[0]) == ("fast", "ListOffsetArray")
    np.testing.assert_array_equal(payload_fast[1][1], [0, 2, 2, 3])

    ra_2d = RaggedArray.from_nested([[[1], [2, 3]]], parent_axes=("a", "b"), ragged_axis="j")
    assert ra_2d.to_awkward() == ("list", [[[1], [2, 3]]])


def test_extra_axis_before_parent_to_list_and_awkward(monkeypatch: pytest.MonkeyPatch) -> None:
    @pipefunc(output_name="resp", mapspec="chunks[i, j*], prompt[k] -> resp[k, i, j*]")
    def respond(chunks: str, prompt: str) -> str:
        return f"{prompt}:{chunks}"

    resp = _map_dict(
        Pipeline([_split_doc, respond]),
        {"doc": ["a b", "", "c"], "prompt": ["p0", "p1"]},
    )["resp"].output
    assert isinstance(resp, RaggedArray)
    assert (resp.logical_axes, resp.extra_axes, resp.shape) == (
        ("k", "i", "j"),
        ("k",),
        (2, 3, None),
    )
    assert resp.to_list() == [
        [["p0:a", "p0:b"], [], ["p0:c"]],
        [["p1:a", "p1:b"], [], ["p1:c"]],
    ]

    # Cut at resp[k, i, j*] and validate fixed_indices on parent axis `i`
    @pipefunc(output_name="upper", mapspec="resp[k, i, j*] -> upper[k, i, j*]")
    def up(resp: str) -> str:
        return resp.upper()

    sub_out = _map_dict(Pipeline([up]), {"resp": resp}, fixed_indices={"i": 2})["upper"].output
    assert (sub_out[0, 2].tolist(), sub_out[1, 2].tolist()) == (["P0:C"], ["P1:C"])

    # to_awkward() uses list fallback cleanly when extra axis precedes parent
    calls = _install_fake_awkward(monkeypatch)
    assert resp.to_awkward() == ("list", resp.to_list())
    assert calls == [("list", resp.to_list())]


def test_integer_ragged_index_transpose_and_to_awkward(monkeypatch: pytest.MonkeyPatch) -> None:
    """Integer ragged indexing transposes surviving extra axes and to_awkward guards fast path."""

    @pipefunc(output_name="v", mapspec="a[i, j*], w[k] -> v[i, j*, d, k]", internal_shape=(3,))
    def make_v(a: int, w: int) -> np.ndarray:
        return np.array([a * 100 + w * 10 + d for d in range(3)])

    v = (
        Pipeline([_range_from_x, make_v])
        .map({"x": [2, 1], "w": [1, 2]}, parallel=False)["v"]
        .output
    )
    assert isinstance(v, RaggedArray)
    assert (v.logical_axes, v.extra_axes) == (("i", "j", "d", "k"), ("k", "d"))

    row0 = v[0, :, :, :]
    assert row0.shape == (2, 3, 2)
    elem00 = v[0, 0, :, :]
    assert elem00.shape == (3, 2)
    assert np.array_equal(elem00, row0[0])
    assert np.array_equal(v[0, 0, 1, :], row0[0, 1, :])
    assert np.array_equal(v[0, 0, :, 1], row0[0, :, 1])
    assert v[0, 0, 2, 1] == row0[0, 2, 1]

    _install_fake_awkward(monkeypatch)

    # 1. Standard 1-parent matching-order unmasked -> fast path
    assert RaggedArray.from_lists([[1, 2], [3]]).astype(np.int64).to_awkward()[0] == "fast"
    # 2. Reordered extra axes -> list fallback preserves logical shape
    assert v.to_awkward() == ("list", v.to_list())
    # 3. Masked flat_data -> list fallback preserves masked slots as None
    masked_flat = np.ma.masked_array([10, 999, 30], mask=[False, True, False], dtype=np.int64)
    masked_ra = RaggedArray(masked_flat, RaggedLayout.from_lengths(("i",), (2,), "j", [2, 1]))
    assert masked_ra.to_awkward() == ("list", [[10, None], [30]])


def test_result_dict_type_cast_ragged() -> None:
    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split_ints(doc: str) -> list[int]:
        return [len(w) for w in doc.split()]

    @pipefunc(output_name="scaled", mapspec="chunks[i, j*] -> scaled[i, j*]")
    def scale(chunks: int) -> float:
        return chunks * 0.5

    results = _map_dict(Pipeline([split_ints, scale]), {"doc": ["hi there", "", "a"]})
    assert (results["chunks"].output.dtype, results["scaled"].output.dtype) == (object, object)

    casted = results.type_cast(inplace=False)
    assert results["chunks"].output.dtype == object
    assert (casted["chunks"].output.dtype, casted["scaled"].output.dtype) == (np.int64, np.float64)
    assert casted["chunks"].output.to_list() == [[2, 5], [], [1]]
    assert casted["scaled"].output.to_list() == [[1.0, 2.5], [], [0.5]]

    results.type_cast(inplace=True)
    assert (results["chunks"].output.dtype, results["scaled"].output.dtype) == (
        np.int64,
        np.float64,
    )


def test_type_cast_heterogeneous_tuple_vs_homogeneous() -> None:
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

    res = Pipeline([make_het, make_hom_var, make_hom_fix, make_lst]).map(
        {"x": [1, 2]},
        parallel=False,
    )
    casted = res.type_cast()
    assert casted["het"].output.dtype == object
    assert casted["het"].output.to_list() == [[1, 1.5], [2, 2.5]]
    assert np.issubdtype(casted["hom_var"].output.dtype, np.integer)
    assert np.issubdtype(casted["hom_fix"].output.dtype, np.integer)
    assert np.issubdtype(casted["lst"].output.dtype, np.floating)
    if has_xarray:
        assert res.to_xarray()["het"].to_numpy().tolist() == [1, 1.5, 2, 2.5]
    if has_xarray and has_pandas:
        assert res.to_dataframe()["het"].tolist() == [1, 1.5, 2, 2.5]


# ===========================================================================
# 2. MapSpec Parsing, Validation & Pipeline Rejections
# ===========================================================================


def test_mapspec_ragged_parsing_and_properties() -> None:
    for expr, is_prod, is_cons, rag_out, reg_out in [
        ("doc[i] -> chunks[i, j*]", True, False, ("chunks",), ()),
        ("chunks[i, j*], prompt[k] -> resp[i, j*, k]", False, True, ("resp",), ()),
        ("doc[i] -> chunks[i, j*], count[i]", True, False, ("chunks",), ("count",)),
    ]:
        spec = MapSpec.from_string(expr)
        assert str(spec) == expr
        assert (spec.has_ragged, spec.is_ragged_producer, spec.is_ragged_consumer) == (
            True,
            is_prod,
            is_cons,
        )
        assert (spec.ragged_axis, spec.ragged_output_names, spec.regular_output_names) == (
            "j",
            rag_out,
            reg_out,
        )

    prod = MapSpec.from_string("doc[i] -> chunks[i, j*]")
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
def test_mapspec_invalid_ragged_syntax_rejected(expr: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        MapSpec.from_string(expr)


def test_pipeline_ragged_validation_and_rejections(tmp_path: Path) -> None:
    # 1. Missing `*` on ragged axis element-wise indexing in downstream consumer
    bad_consumer = pipefunc(output_name="emb", mapspec="chunks[i, j] -> emb[i, j]")(
        lambda chunks: len(chunks),
    )
    with pytest.raises(ValueError, match="is ragged along axis 'j'"):
        Pipeline([_split_doc, bad_consumer])

    # 2. Column slice across ragged axis on multi-parent & root ragged inputs
    col_slice = pipefunc(output_name="z", mapspec="y[:, b, j*] -> z[b, j*]")(lambda y: len(y))

    with pytest.raises(ValueError, match="Column slicing across ragged axis"):
        Pipeline([_range_2d, col_slice])

    p_root_col = Pipeline([col_slice])
    ra_parent_slice = RaggedArray.from_nested(
        [[[1], [2]], [[3], [4]]],
        parent_axes=("a", "b"),
        ragged_axis="j",
    )
    for bad_input in ([[[1], [2]], [[3], [4]]], ra_parent_slice):
        with pytest.raises(ValueError, match="Column slicing across ragged axis"):
            p_root_col.map({"y": bad_input}, parallel=False)

    # 3. `internal_shape` on ragged producer (both on @pipefunc and via map internal_shapes)
    with pytest.raises(ValueError, match="internal_shape"):
        pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]", internal_shape=(2,))(
            lambda doc: doc.split(),
        )

    with pytest.raises(ValueError, match="internal_shape"):
        _map_dict(Pipeline([_split_doc]), {"doc": ["a b"]}, internal_shapes={"chunks": (2,)})

    # 4. `fixed_indices` on ragged axis
    p_basic = _make_basic_pipeline()
    with pytest.raises(ValueError, match="Cannot fix ragged axis"):
        _map_dict(p_basic, {"doc": ["a b"]}, fixed_indices={"j": 0})

    # 5. adaptive.create_learners rejection
    if has_adaptive:
        from pipefunc.map.adaptive import create_learners

        with pytest.raises(NotImplementedError, match="Ragged"):
            create_learners(p_basic, {"doc": ["a b"]}, run_folder=tmp_path / "adaptive")


def test_regular_and_non_mapspec_producers_consumed_as_ragged_rejected() -> None:
    def _inc(chunks: int) -> int:
        return chunks + 1

    rag_cons = pipefunc(output_name="out", mapspec="chunks[i, j*] -> out[i, j*]")(_inc)
    reg_prod = pipefunc(output_name="chunks", mapspec="x[i, j] -> chunks[i, j]")(lambda x: x)
    auto_prod = pipefunc(output_name="chunks", internal_shape=(2, 2))(
        lambda: np.zeros((2, 2), dtype=int),
    )
    raw_prod = pipefunc(output_name="chunks")(lambda: [[1, 2], [3]])

    bad_producers: list[tuple[Any, str]] = [
        (reg_prod, "produced as a regular array"),
        (auto_prod, "produced as a regular array"),
        (raw_prod, "producer MapSpec with at least one regular parent axis"),
    ]
    for prod, match in bad_producers:
        with pytest.raises(ValueError, match=match):
            Pipeline([prod, rag_cons])


@pytest.mark.parametrize(
    "bad_row",
    ["bare string", b"bare bytes", bytearray(b"abc"), {"k": "v"}, {1, 2, 3}, 42, np.array(5)],
)
def test_disallowed_ragged_row_types(bad_row: Any) -> None:
    with pytest.raises(TypeError):
        validate_ragged_row(bad_row, "chunks", "split")

    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def bad_producer(doc: int) -> Any:
        return bad_row

    with pytest.raises(TypeError):
        _map_dict(Pipeline([bad_producer]), {"doc": [1]})


def test_non_mapspec_downstream_and_type_validation() -> None:
    @pipefunc(output_name="stats")
    def aggregate(chunks: RaggedArray) -> tuple[int, list[int]]:
        assert isinstance(chunks, RaggedArray)
        return chunks.total, chunks.lengths.tolist()

    results = _map_dict(
        Pipeline([_split_doc, aggregate], validate_type_annotations=True),
        {"doc": ["a b", "", "c d e"]},
    )
    assert results["stats"].output == (5, [2, 0, 3])

    @pipefunc(output_name="bad_stats")
    def bad_agg(chunks: int) -> int:
        return chunks

    with pytest.raises(TypeError, match="Inconsistent type annotations"):
        Pipeline([_split_doc, bad_agg], validate_type_annotations=True)


def test_type_validation_ragged_reducer_with_extra_axes_vs_whole_ragged() -> None:
    """Slicing only extra/internal+ragged axes yields ndarray; slicing parent+ragged yields RaggedArray."""

    @pipefunc(output_name="out", mapspec="a[i, j*], v[k] -> out[k, i, j*, p]", internal_shape="?")
    def expand(a: int, v: int) -> np.ndarray:
        return np.array([a + v, a - v])

    def _as_ra(out: RaggedArray) -> int:
        return out.total

    def _as_nd(out: np.ndarray) -> int:
        return int(out.size)

    ok_consumers: list[Any] = [
        pipefunc(output_name="per_parent", mapspec="out[:, i, :, :] -> per_parent[i]")(_as_nd),
        pipefunc(output_name="whole_ok", mapspec="out[k, :, :, :] -> whole_ok[k]")(_as_ra),
        pipefunc(output_name="whole_none_ok")(_as_ra),
    ]
    bad_consumers: list[Any] = [
        pipefunc(output_name="whole_bad", mapspec="out[k, :, :, :] -> whole_bad[k]")(_as_nd),
        pipefunc(output_name="whole_none_bad")(_as_nd),
    ]
    for ok_fn in ok_consumers:
        Pipeline([_range_from_x, expand, ok_fn])
    for bad_fn in bad_consumers:
        with pytest.raises(TypeError, match="Inconsistent type annotations"):
            Pipeline([_range_from_x, expand, bad_fn])


# ===========================================================================
# 3. Core Execution Patterns
# ===========================================================================


def test_basic_producer_consumer_reducer() -> None:
    docs = ["hello world", "a b c", "single"]
    _assert_basic_outputs(_map_dict(_make_basic_pipeline(), {"doc": docs}), docs)


def test_multi_parent_consumer_reducer_and_partial_slice() -> None:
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

    x = np.array([[2, 0, 1], [3, 1, 0]])
    results = _map_dict(Pipeline([_range_2d, consume, reduce_row, partial_slice]), {"x": x})
    assert isinstance(results["y"].output, RaggedArray)
    assert results["y"].output.shape == (2, 3, None)
    expected_z = [[[0, 10], [], [0]], [[0, 10, 20], [0], []]]
    assert results["z"].output.to_list() == expected_z
    assert results["s"].output.tolist() == [[10, 0, 0], [30, 0, 0]]
    assert results["sub"].output.tolist() == expected_z


def test_reducer_slicing_leading_parent_caches_storage_array(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reducer slicing leading parent while fixing later parent caches raw.to_array() once."""

    @pipefunc(output_name="s", mapspec="y[:, b, :] -> s[b]")
    def red_b(y: RaggedArray) -> int:
        return y.total

    to_array_calls = {"n": 0}
    orig_to_array = DictArray.to_array

    def spy_to_array(self: DictArray, *args: Any, **kwargs: Any) -> Any:
        to_array_calls["n"] += 1
        return orig_to_array(self, *args, **kwargs)

    monkeypatch.setattr(DictArray, "to_array", spy_to_array)
    res = _map_dict(Pipeline([_range_2d, red_b]), {"x": np.array([[1, 2, 3, 4], [2, 1, 0, 3]])})
    assert res["s"].output.tolist() == [3, 3, 3, 7]
    # y.to_array() is read once for the reducer plan (not 4 times for n_b=4) + once for return_results
    assert to_array_calls["n"] <= 3


def test_parent_axis_join() -> None:
    score = pipefunc(output_name="score", mapspec="chunks[i, j*], weight[i] -> score[i, j*]")(
        lambda chunks, weight: len(chunks) * weight,
    )

    res = _map_dict(
        Pipeline([_split_doc, score]),
        {"doc": ["hi world", "", "abc"], "weight": [2, 100, 3]},
    )
    assert res["score"].output.to_list() == [[4, 10], [], [9]]


def test_extra_regular_broadcast_axes_both_orders_and_reducer() -> None:
    apply_tail = pipefunc(
        output_name="resp_tail",
        mapspec="chunks[i, j*], prompt[k] -> resp_tail[i, j*, k]",
    )(lambda chunks, prompt: f"{prompt}:{chunks}")
    apply_head = pipefunc(
        output_name="resp_head",
        mapspec="prompt[k], chunks[i, j*] -> resp_head[k, i, j*]",
    )(lambda prompt, chunks: f"{prompt}:{chunks}")
    join_row = pipefunc(output_name="summary", mapspec="resp_tail[i, :, k] -> summary[i, k]")(
        lambda resp_tail: "|".join(resp_tail.tolist()),
    )

    results = _map_dict(
        Pipeline([_split_doc, apply_tail, apply_head, join_row]),
        {"doc": ["a b", "", "c"], "prompt": ["P0", "P1"]},
    )
    rt, rh = results["resp_tail"].output, results["resp_head"].output
    assert (rt.shape, rh.shape) == ((3, None, 2), (2, 3, None))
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
    @pipefunc(
        output_name="vec",
        mapspec="chunks[i, j*] -> vec[i, j*, d]",
        internal_shape=internal_shape,  # type: ignore[arg-type]
    )
    def embed_vec(chunks: str) -> np.ndarray:
        n = len(chunks)
        return np.array([n, n + 1, n + 2])

    vec = _map_dict(Pipeline([_split_doc, embed_vec]), {"doc": ["hi there", "", "x"]})["vec"].output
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

    res_match = _map_dict(Pipeline([split_and_score, combine]), {"doc": ["ab c", "", "def"]})
    assert res_match["chunks"].output.to_list() == [["ab", "c"], [], ["def"]]
    assert res_match["scores"].output.to_list() == [[2, 1], [], [3]]
    assert res_match["weighted"].output.to_list() == [["ab(2)", "c(1)"], [], ["def(3)"]]

    # 2. Mismatched lengths raise ValueError
    @pipefunc(output_name=("a", "b"), mapspec="doc[i] -> a[i, j*], b[i, j*]")
    def mismatched(doc: str) -> tuple[list[str], list[int]]:
        return doc.split(), [1]

    with pytest.raises(ValueError, match="length"):
        _map_dict(Pipeline([mismatched]), {"doc": ["one two"]})

    # 3. Mixed ragged + regular outputs
    @pipefunc(output_name=("chunks", "count"), mapspec="doc[i] -> chunks[i, j*], count[i]")
    def split_and_count(doc: str) -> tuple[list[str], int]:
        words = doc.split()
        return words, len(words)

    res_mixed = _map_dict(Pipeline([split_and_count]), {"doc": ["a b", "", "c d e"]})
    assert res_mixed["chunks"].output.to_list() == [["a", "b"], [], ["c", "d", "e"]]
    assert res_mixed["count"].output.tolist() == [2, 0, 3]


def test_root_ragged_inputs_and_defaults() -> None:
    @pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
    def double(chunks: int) -> int:
        return chunks * 2

    pipeline = Pipeline([double, _sum_emb])
    nested = [[1, 2], [], [3, 4, 5]]

    r_list = _map_dict(pipeline, {"chunks": nested})
    assert r_list["emb"].output.to_list() == [[2, 4], [], [6, 8, 10]]
    assert r_list["summary"].output.tolist() == [6, 0, 24]

    r_ra = _map_dict(pipeline, {"chunks": RaggedArray.from_lists(nested)})
    assert r_ra["emb"].output == r_list["emb"].output
    assert r_ra["summary"].output.tolist() == [6, 0, 24]

    @pipefunc(output_name="out", mapspec="items[i, j*] -> out[i, j*]")
    def inc(items: int = [[1, 2], [3]]) -> int:  # type: ignore[assignment]
        return items + 1

    assert _map_dict(Pipeline([inc]), {})["out"].output.to_list() == [[2, 3], [4]]


def test_fixed_indices_on_parent_and_broadcast_axes() -> None:
    apply = pipefunc(output_name="resp", mapspec="chunks[i, j*], prompt[k] -> resp[i, j*, k]")(
        lambda chunks, prompt: f"{prompt}:{chunks}",
    )
    summarize = pipefunc(output_name="summary", mapspec="resp[i, :, k] -> summary[i, k]")(
        lambda resp: len(resp),
    )

    pipeline = Pipeline([_split_doc, apply, summarize])
    inputs = {"doc": ["a b", "c", "d e f"], "prompt": ["P0", "P1"]}

    r_int = _map_dict(pipeline, inputs, fixed_indices={"i": 2, "k": 1})
    assert r_int["chunks"].output[2].tolist() == ["d", "e", "f"]
    assert r_int["resp"].output[2, :, 1].tolist() == ["P1:d", "P1:e", "P1:f"]
    assert r_int["summary"].output[2, 1] == 3

    r_slice = _map_dict(pipeline, inputs, fixed_indices={"i": slice(0, 2)})
    assert (r_slice["chunks"].output[0].tolist(), r_slice["chunks"].output[1].tolist()) == (
        ["a", "b"],
        ["c"],
    )
    assert (r_slice["summary"].output[0, 0], r_slice["summary"].output[1, 1]) == (2, 1)


def test_independent_branches_sharing_axis_label(tmp_path: Path) -> None:
    split = pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")(
        lambda x: list(range(x)),
    )
    double = pipefunc(output_name="doubled", mapspec="chunks[i, j*] -> doubled[i, j*]")(
        lambda chunks: chunks * 2,
    )
    scale = pipefunc(output_name="reg", mapspec="v[i] -> reg[i]")(lambda v: v * 10)
    pipeline = Pipeline([split, double, scale])
    inputs = {"x": [1, 2], "v": [3]}

    for resume in (False, True):
        res = _map_disk(pipeline, inputs, tmp_path, resume=resume)
        assert (res["chunks"].output.to_list(), res["doubled"].output.to_list()) == (
            [[0], [0, 1]],
            [[0], [0, 2]],
        )
        assert res["reg"].output.tolist() == [30]

    # Joining mismatched inputs in the SAME MapSpec still raises
    bad_join = pipefunc(output_name="bad", mapspec="x[i], v[i] -> bad[i, j*]")(lambda x, v: [x + v])
    with pytest.raises(ValueError, match="Dimension mismatch"):
        _map_dict(Pipeline([bad_join]), inputs)


def test_reserved_savez_output_names(tmp_path: Path) -> None:
    make_file = pipefunc(output_name="file", mapspec="x[i] -> file[i, j*]")(
        lambda x: list(range(x)),
    )
    make_ap = pipefunc(output_name="allow_pickle", mapspec="x[i] -> allow_pickle[i, j*]")(
        lambda x: [x * 10] * x,
    )
    pipeline = Pipeline([make_file, make_ap])
    expected = ([[0], [0, 1, 2]], [[10], [30, 30, 30]])

    for resume in (False, True):
        res = _map_disk(pipeline, {"x": [1, 3]}, tmp_path, resume=resume)
        assert (res["file"].output.to_list(), res["allow_pickle"].output.to_list()) == expected
    loaded_file, loaded_ap = load_outputs("file", "allow_pickle", run_folder=tmp_path)
    assert (loaded_file.to_list(), loaded_ap.to_list()) == expected


# ===========================================================================
# 4. Runners, Executors, Storage Backends, Progress & Caching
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
    sync_kw: dict[str, Any] = {
        "run_folder": tmp_path / "sync",
        "parallel": False,
        "storage": "dict",
    }
    r_sync = (
        run_map(pipeline, {"doc": docs}, **sync_kw)
        if strategy == "generation"
        else pipeline.map({"doc": docs}, scheduling_strategy="eager", **sync_kw)
    )
    _assert_basic_outputs(r_sync, docs)

    with ThreadPoolExecutor(max_workers=2) as ex:
        async_kw: dict[str, Any] = {
            "run_folder": tmp_path / "async",
            "executor": ex,
            "storage": "dict",
        }
        async_map = (
            run_map_async(pipeline, {"doc": docs}, **async_kw)
            if strategy == "generation"
            else pipeline.map_async({"doc": docs}, scheduling_strategy="eager", **async_kw)
        )
        _assert_basic_outputs(await async_map.task, docs)


@pytest.mark.parametrize("executor_kind", ["none", "thread", "process"])
def test_all_three_executors(tmp_path: Path, executor_kind: str) -> None:
    docs = ["alpha beta", "", "gamma"]
    ex_cm: Any = (
        contextlib.nullcontext(None)
        if executor_kind == "none"
        else (ThreadPoolExecutor if executor_kind == "thread" else ProcessPoolExecutor)(
            max_workers=2,
        )
    )
    with ex_cm as ex:
        results = _make_basic_pipeline().map(
            {"doc": docs},
            run_folder=tmp_path,
            parallel=ex is not None,
            executor=ex,
            storage="file_array",
        )
    _assert_basic_outputs(results, docs)


@pytest.mark.parametrize("storage", _ALL_STORAGES)
@pytest.mark.parametrize("docs", [["hi there", "", "z"], ["", ""]])
def test_all_storage_backends_and_total_zero(tmp_path: Path, storage: str, docs: list[str]) -> None:
    results = _map_disk(_make_basic_pipeline(), {"doc": docs}, tmp_path, storage=storage)
    _assert_basic_outputs(results, docs)

    loaded_chunks = load_outputs("chunks", run_folder=tmp_path)
    assert isinstance(loaded_chunks, RaggedArray)
    assert loaded_chunks.to_list() == [d.split() for d in docs]
    _assert_basic_outputs(load_all_outputs(run_folder=tmp_path), docs)


@pytest.mark.parametrize("storage", _DISK_STORAGES)
def test_return_results_false_with_process_pool_and_load(tmp_path: Path, storage: str) -> None:
    docs = ["hello world", "", "ok"]
    with ProcessPoolExecutor(max_workers=2) as ex:
        ret = _make_basic_pipeline().map(
            {"doc": docs},
            run_folder=tmp_path,
            executor=ex,
            storage=storage,
            return_results=False,
        )
    assert ret == {}
    chunks, emb, summary = load_outputs("chunks", "emb", "summary", run_folder=tmp_path)
    _assert_basic_outputs({"chunks": chunks, "emb": emb, "summary": summary}, docs)

    all_out = load_all_outputs(run_folder=tmp_path)
    assert all_out["chunks"] == chunks
    assert all_out["emb"] == emb
    assert all_out["summary"].tolist() == [10, 0, 2]


def test_show_progress_headless_and_total_zero(tmp_path: Path) -> None:
    pipeline = _make_basic_pipeline()
    res_ne = _map_dict(
        pipeline,
        {"doc": ["a b", "", "c"]},
        run_folder=tmp_path / "ne",
        show_progress="headless",
    )
    assert res_ne["summary"].output.tolist() == [2, 0, 1]
    res_em = _map_dict(
        pipeline,
        {"doc": ["", ""]},
        run_folder=tmp_path / "em",
        show_progress="headless",
    )
    assert (res_em["chunks"].output.total, res_em["summary"].output.tolist()) == (0, [0, 0])


def test_cached_generator_rejected_and_cached_list_reusable() -> None:
    @pipefunc(output_name="gen_out", mapspec="x[i] -> gen_out[i, j*]", cache=True)
    def gen_prod(x: int) -> Any:
        return (v for v in range(x))

    with pytest.raises(TypeError, match="reusable sequence"):
        _map_dict(Pipeline([gen_prod], cache_type="simple"), {"x": [2, 2]})

    calls: list[int] = []

    @pipefunc(output_name="list_out", mapspec="x[i] -> list_out[i, j*]", cache=True)
    def list_prod(x: int) -> list[int]:
        calls.append(x)
        return [x, x + 1]

    res = _map_dict(Pipeline([list_prod], cache_type="simple"), {"x": [2, 2, 3, 2]})
    assert calls == [2, 3]
    assert res["list_out"].output.to_list() == [[2, 3], [2, 3], [3, 4], [2, 3]]


@pytest.mark.parametrize("cache_type", ["simple", "hybrid"])
def test_cache_replayable_with_output_picker(cache_type: str) -> None:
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
    for _ in range(2):
        res = _map_dict(pipeline, {"x": [2, 2]})
        assert calls == 1
        assert res["chunks"].output.to_list() == [[0, 1], [0, 1]]
        assert res["count"].output.tolist() == [2, 2]


def test_producer_cache_respects_swapped_output_picker() -> None:
    """Swapping output_picker via Pipeline.replace misses old picker's cache key and recomputes."""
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
    res1 = _map_dict(pipeline, {"x": [0]})
    assert (calls["n"], res1["a"].output.to_list(), res1["b"].output.to_list()) == (1, [[1]], [[2]])

    pipeline.replace(make_pair.copy(output_picker=lambda r, n: r[1] if n == "a" else r[0]))
    res2 = _map_dict(pipeline, {"x": [0]})
    assert (calls["n"], res2["a"].output.to_list(), res2["b"].output.to_list()) == (2, [[2]], [[1]])

    # Same swapped picker hits cache on subsequent runs
    res3 = _map_dict(pipeline, {"x": [0]})
    assert (calls["n"], res3["a"].output.to_list(), res3["b"].output.to_list()) == (2, [[2]], [[1]])


@dataclass
class _IterContainer:
    chunks: Any


@pytest.mark.parametrize("cache_type", ["simple", "hybrid", "lru", "disk"])
def test_producer_cache_dataclass_iterator_all_cache_types(
    cache_type: str,
    tmp_path: Path,
) -> None:
    """Custom container holding a single-pass iterator caches picked rows across all cache types."""
    calls = 0

    @pipefunc(
        output_name="chunks",
        mapspec="x[i] -> chunks[i, j*]",
        cache=True,
        output_picker=lambda r, _n: list(r.chunks),
    )
    def make_rows(x: int) -> _IterContainer:
        nonlocal calls
        calls += 1
        return _IterContainer(chunks=iter(range(x)))

    cache_kwargs = {"cache_dir": tmp_path / "cache"} if cache_type == "disk" else None
    pipeline = Pipeline([make_rows], cache_type=cache_type, cache_kwargs=cache_kwargs)  # type: ignore[arg-type]
    for _ in range(2):
        res = _map_dict(pipeline, {"x": [2, 2]})
        assert calls == 1
        assert res["chunks"].output.to_list() == [[0, 1], [0, 1]]


def test_producer_cache_isolated_across_pipeline_replace() -> None:
    """Ragged producer cache namespace does not collide on sibling-ragged swap or regular switch."""

    # 1. Changing which sibling output is ragged must not collide (no KeyError)
    @pipefunc(
        output_name=("a", "b"),
        mapspec="x[i] -> a[i, j*], b[i]",
        cache=True,
        output_picker=lambda r, n: list(r[n]),
    )
    def pair_prod(x: int) -> dict[str, Any]:
        return {"a": iter(range(x)), "b": iter(range(x + 1))}

    p_swap = Pipeline([pair_prod], cache_type="simple")
    res1 = _map_dict(p_swap, {"x": [2]})
    assert res1["a"].output.to_list() == [[0, 1]]
    assert res1["b"].output.tolist() == [[0, 1, 2]]

    p_swap.replace(pair_prod.copy(mapspec="x[i] -> a[i], b[i, j*]"))
    res2 = _map_dict(p_swap, {"x": [2]})
    assert res2["a"].output.tolist() == [[0, 1]]
    assert res2["b"].output.to_list() == [[0, 1, 2]]

    # 2. Switching a ragged producer to a regular MapSpec must not leak internal cache entries
    seen_types: list[type] = []

    def regular_picker(result: Any, name: str) -> Any:
        seen_types.append(type(result))
        return list(result[name])

    @pipefunc(
        output_name="a",
        mapspec="x[i] -> a[i, j*]",
        cache=True,
        output_picker=regular_picker,
    )
    def single_prod(x: int) -> dict[str, Any]:
        return {"a": iter(range(x))}

    p_reg = Pipeline([single_prod], cache_type="simple")
    res_rag = _map_dict(p_reg, {"x": [2]})
    assert res_rag["a"].output.to_list() == [[0, 1]]

    p_reg.replace(single_prod.copy(mapspec="x[i] -> a[i]"))
    res_reg = _map_dict(p_reg, {"x": [2]})
    assert res_reg["a"].output.tolist() == [[0, 1]]
    assert seen_types == [dict, dict]


def test_producer_cache_picker_body_change_and_unpicklable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DiskCache invalidates when module-level picker body changes; unpicklable bypasses cache."""
    # (a) Module-level picker with same (module, qualname) but edited body invalidates DiskCache
    mod = types.ModuleType("_test_ragged_picker_body_mod")
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    exec("def pick(r, _n):\n    return [v + 1 for v in r]\n", mod.__dict__)  # noqa: S102
    pick_v1 = mod.pick
    v1_pickled = cloudpickle.dumps(pick_v1)
    v1_key = _output_picker_key(pick_v1)

    calls = [0]
    cache_dir = tmp_path / "picker_disk_cache"

    def _make_prod(picker: Any) -> Any:
        @pipefunc(
            output_name="chunks",
            mapspec="x[i] -> chunks[i, j*]",
            cache=True,
            output_picker=picker,
        )
        def make_rows(x: int) -> list[int]:
            calls[0] += 1
            return list(range(x))

        return make_rows

    p1 = Pipeline([_make_prod(pick_v1)], cache_type="disk", cache_kwargs={"cache_dir": cache_dir})
    res1 = _map_dict(p1, {"x": [2]})
    assert calls[0] == 1
    assert res1["chunks"].output.to_list() == [[1, 2]]

    exec("def pick(r, _n):\n    return [v + 100 for v in r]\n", mod.__dict__)  # noqa: S102
    pick_v2 = mod.pick
    assert cloudpickle.dumps(pick_v2) == v1_pickled
    assert _output_picker_key(pick_v2) != v1_key

    p2 = Pipeline([_make_prod(pick_v2)], cache_type="disk", cache_kwargs={"cache_dir": cache_dir})
    res2 = _map_dict(p2, {"x": [2]})
    assert calls[0] == 2
    assert res2["chunks"].output.to_list() == [[100, 101]]

    # Repeated run with updated picker hits DiskCache cleanly
    res2_again = _map_dict(p2, {"x": [2]})
    assert calls[0] == 2
    assert res2_again["chunks"].output.to_list() == [[100, 101]]

    # (b) Unpicklable picker cleanly bypasses cache without crashing or returning stale hits
    class _LockPicker:
        def __init__(self, offset: int) -> None:
            self.lock = threading.Lock()
            self.offset = offset

        def __call__(self, r: Any, _n: str) -> Any:
            with self.lock:
                return [v + self.offset for v in r]

    picker_a = _LockPicker(10)
    picker_b = _LockPicker(20)
    assert _output_picker_key(picker_a) is _UNHASHABLE_PICKER

    lock_calls = 0

    @pipefunc(
        output_name="chunks",
        mapspec="x[i] -> chunks[i, j*]",
        cache=True,
        output_picker=picker_a,
    )
    def make_locked(x: int) -> list[int]:
        nonlocal lock_calls
        lock_calls += 1
        return list(range(x))

    p_lock = Pipeline(
        [make_locked],
        cache_type="disk",
        cache_kwargs={"cache_dir": tmp_path / "lock_cache"},
    )
    assert _map_dict(p_lock, {"x": [2]})["chunks"].output.to_list() == [[10, 11]]
    assert _map_dict(p_lock, {"x": [2]})["chunks"].output.to_list() == [[10, 11]]
    assert lock_calls == 2

    p_lock.replace(make_locked.copy(output_picker=picker_b))
    assert _map_dict(p_lock, {"x": [2]})["chunks"].output.to_list() == [[20, 21]]
    assert lock_calls == 3


@pytest.mark.parametrize("cache_type", ["simple", "hybrid"])
def test_producer_cache_with_draining_iterator_and_output_picker(cache_type: str) -> None:
    """Draining iterator inside dict + output_picker returns full rows on cache hit without mutation leak."""
    calls = [0]

    @pipefunc(
        output_name=("chunks", "count"),
        mapspec="x[i] -> chunks[i, j*], count[i]",
        cache=True,
        output_picker=lambda r, n: list(r[n]) if n == "chunks" else r[n],
    )
    def make_rows(x: int) -> dict[str, Any]:
        calls[0] += 1
        return {"chunks": iter(range(x)), "count": x}

    pipeline = Pipeline([make_rows], cache_type=cache_type)  # type: ignore[arg-type]
    res1 = _map_dict(pipeline, {"x": [2, 2]})
    assert calls[0] == 1
    assert res1["chunks"].output.to_list() == [[0, 1], [0, 1]]
    assert res1["count"].output.tolist() == [2, 2]

    # Mutating returned output must not corrupt the cached entry
    res1["chunks"].output.flat_data[0] = 999

    res2 = _map_dict(pipeline, {"x": [2, 2]})
    assert calls[0] == 1
    assert res2["chunks"].output.to_list() == [[0, 1], [0, 1]]
    assert res2["count"].output.tolist() == [2, 2]


@pytest.mark.parametrize("cache_type", ["simple", "hybrid"])
def test_producer_cache_with_direct_generator_output(cache_type: str) -> None:
    """Direct generator ragged producer materialized by output_picker caches cleanly."""
    calls = 0

    @pipefunc(
        output_name="chunks",
        mapspec="x[i] -> chunks[i, j*]",
        cache=True,
        output_picker=lambda r, _n: list(r),
    )
    def gen_rows(x: int) -> Any:
        nonlocal calls
        calls += 1
        yield from range(x)

    pipeline = Pipeline([gen_rows], cache_type=cache_type)  # type: ignore[arg-type]
    for _ in range(2):
        res = _map_dict(pipeline, {"x": [2, 2]})
        assert calls == 1
        assert res["chunks"].output.to_list() == [[0, 1], [0, 1]]


@pytest.mark.parametrize("cache_type", ["simple", "hybrid"])
def test_producer_cache_draining_iterator_swapped_output_picker(cache_type: str) -> None:
    """Swapping output_picker on a cached iterator producer recomputes and overwrites cache."""
    calls = 0

    @pipefunc(
        output_name=("a", "b"),
        mapspec="x[i] -> a[i, j*], b[i, j*]",
        cache=True,
        output_picker=lambda r, n: list(r[0]) if n == "a" else list(r[1]),
    )
    def make_pair(x: int) -> tuple[Any, Any]:
        nonlocal calls
        calls += 1
        return (iter([x + 1]), iter([x + 2]))

    pipeline = Pipeline([make_pair], cache_type=cache_type)  # type: ignore[arg-type]
    res1 = _map_dict(pipeline, {"x": [0]})
    assert (calls, res1["a"].output.to_list(), res1["b"].output.to_list()) == (1, [[1]], [[2]])

    pipeline.replace(
        make_pair.copy(output_picker=lambda r, n: list(r[1]) if n == "a" else list(r[0])),
    )
    res2 = _map_dict(pipeline, {"x": [0]})
    assert (calls, res2["a"].output.to_list(), res2["b"].output.to_list()) == (2, [[2]], [[1]])

    res3 = _map_dict(pipeline, {"x": [0]})
    assert (calls, res3["a"].output.to_list(), res3["b"].output.to_list()) == (2, [[2]], [[1]])


@pytest.mark.parametrize("cache_type", ["simple", "hybrid"])
def test_invalid_ragged_row_does_not_pollute_cache(cache_type: str) -> None:
    """Validation failure on ragged output must NOT populate the cache."""
    attempt = {"n": 0}

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]", cache=True)
    def flaky(x: int) -> Any:
        attempt["n"] += 1
        if attempt["n"] == 1:
            return "not-a-list"
        return [x, x + 1]

    pipeline = Pipeline([flaky], cache_type=cache_type)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must return a sequence"):
        _map_dict(pipeline, {"x": [1]})

    res = _map_dict(pipeline, {"x": [1, 1]})
    assert attempt["n"] == 2
    assert res["chunks"].output.to_list() == [[1, 2], [1, 2]]


# ===========================================================================
# 5. Pipeline Composition & Integrations
# ===========================================================================


def test_subpipeline_cut_and_parent_axis_order(tmp_path: Path) -> None:
    @pipefunc(output_name="summary", mapspec="chunks[i, :] -> summary[i]")
    def summarize(chunks: np.ndarray) -> str:
        return "|".join(chunks.tolist())

    @pipefunc(output_name="total_count")
    def count_all(chunks: RaggedArray) -> int:
        return chunks.total

    full = Pipeline([_split_doc, summarize, count_all])
    orig_chunks = _map_dict(full, {"doc": ["a b", "", "c d e"]})["chunks"].output
    assert isinstance(orig_chunks, RaggedArray)

    # Subpipeline cut at `chunks` has NO `*` in its mapspecs
    sub = full.subpipeline(inputs={"chunks"}, output_names={"summary", "total_count"})
    sub_res = _map_disk(sub, {"chunks": orig_chunks}, tmp_path)
    assert sub_res["summary"].output.tolist() == ["a|b", "", "c|d|e"]
    assert sub_res["total_count"].output == 5

    sub_fixed = _map_dict(
        full.subpipeline(inputs={"chunks"}, output_names={"summary"}),
        {"chunks": orig_chunks},
        fixed_indices={"i": 2},
    )
    assert sub_fixed["summary"].output[2] == "c|d|e"
    resumed_summary = _map_disk(sub, {"chunks": orig_chunks}, tmp_path, resume=True)["summary"]
    assert resumed_summary.output.tolist() == ["a|b", "", "c|d|e"]
    if has_xarray:
        assert sub_res.to_xarray()["summary"].to_numpy().tolist() == ["a|b", "", "c|d|e"]

    # Consumer placing parent axis after ragged axis is rejected (MapSpec, Pipeline, RaggedArray)
    with pytest.raises(ValueError, match="must precede ragged axis"):
        pipefunc(output_name="bad_out", mapspec="chunks[i, j*] -> bad_out[j*, i]")(
            lambda chunks: len(chunks),
        )

    bad_order2d = pipefunc(output_name="bad_out2d", mapspec="y[a, b, j*] -> bad_out2d[a, j*, b]")(
        lambda y: y,
    )
    with pytest.raises(ValueError, match="cannot appear after ragged axis"):
        Pipeline([_range_2d, bad_order2d])

    with pytest.raises(ValueError, match="cannot appear after ragged axis"):
        RaggedArray(
            orig_chunks.flat_data,
            orig_chunks.layout,
            logical_axes=("j", "i"),
            extra_axes=(),
        )


def test_subpipeline_leading_broadcast_axis_and_parent_slice_rejection() -> None:
    """subpipeline cut at ragged intermediate with leading broadcast axis runs cleanly."""
    broadcast_step = pipefunc(output_name="resp", mapspec="p[k], a[i, j*] -> resp[k, i, j*]")(
        lambda p, a: p * 10 + a,
    )
    combine_k = pipefunc(output_name="out", mapspec="resp[:, i, j*] -> out[i, j*]")(
        lambda resp: int(np.sum(resp)),
    )

    full = Pipeline([_range_from_x, broadcast_step, combine_k])
    full_res = full.map({"x": [2, 0, 1], "p": [1, 2, 3]}, parallel=False)

    sub = full.subpipeline(inputs={"resp"}, output_names={"out"})
    sub_res = sub.map({"resp": full_res["resp"].output}, parallel=False)
    assert (
        sub_res["out"].output.to_list() == full_res["out"].output.to_list() == [[63, 66], [], [63]]
    )

    # Slicing an actual parent axis of a RaggedArray root still raises ValueError
    ra_two_parents = RaggedArray.from_nested(
        [[[1, 2], [3]], [[4], [5, 6]]],
        parent_axes=("k", "i"),
        ragged_axis="j",
    )
    with pytest.raises(ValueError, match="Column slicing across ragged axis"):
        sub.map({"resp": ra_two_parents}, parallel=False)


def test_subpipeline_cut_with_mapped_leading_broadcast_axis() -> None:
    """subpipeline cut at resp[k, i, j*] -> out[i, j*, k] handles leading broadcast axis statically."""
    broadcast_step = pipefunc(output_name="resp", mapspec="p[k], a[i, j*] -> resp[k, i, j*]")(
        lambda p, a: p * 10 + a,
    )
    reorder_out = pipefunc(output_name="out", mapspec="resp[k, i, j*] -> out[i, j*, k]")(
        lambda resp: resp + 1,
    )

    full = Pipeline([_range_from_x, broadcast_step, reorder_out])
    full_res = full.map({"x": [2, 0, 1], "p": [1, 2]}, parallel=False)

    sub = full.subpipeline(inputs={"resp"}, output_names={"out"})
    sub_res = sub.map({"resp": full_res["resp"].output}, parallel=False)
    assert sub_res["out"].output == full_res["out"].output

    # Multi-hop: resp[k, i, j*] -> mid[k, i, j*] -> out[i, j*, k]
    mid_step = pipefunc(output_name="mid", mapspec="resp[k, i, j*] -> mid[k, i, j*]")(
        lambda resp: resp * 2,
    )
    reorder_mid = pipefunc(output_name="out", mapspec="mid[k, i, j*] -> out[i, j*, k]")(
        lambda mid: mid + 1,
    )
    full_mh = Pipeline([_range_from_x, broadcast_step, mid_step, reorder_mid])
    full_mh_res = full_mh.map({"x": [2, 0, 1], "p": [1, 2]}, parallel=False)
    sub_mh = full_mh.subpipeline(inputs={"resp"}, output_names={"out"})
    sub_mh_res = sub_mh.map({"resp": full_mh_res["resp"].output}, parallel=False)
    assert sub_mh_res["out"].output == full_mh_res["out"].output

    # Runtime validation still rejects a RaggedArray where k is an actual parent axis
    ra_two_parents = RaggedArray.from_nested(
        [[[1, 2], [3]], [[4], [5, 6]]],
        parent_axes=("k", "i"),
        ragged_axis="j",
    )
    with pytest.raises(ValueError, match="cannot appear after ragged axis"):
        sub.map({"resp": ra_two_parents}, parallel=False)

    # Static validation still rejects when all candidate axes before j* appear after j*
    bad_reorder = pipefunc(output_name="out", mapspec="resp[k, i, j*], m[x] -> out[x, j*, k, i]")(
        lambda resp, m: resp + m,
    )
    with pytest.raises(ValueError, match="cannot appear after ragged axis"):
        Pipeline([bad_reorder])


def test_subpipeline_cut_join_with_mapped_leading_broadcast_axis() -> None:
    """Subpipeline cuts joining r[k, i, j*] and b[i, j*] refine static root parent_axes cleanly."""
    make_b = pipefunc(output_name="b", mapspec="x[i] -> b[i, j*]")(
        lambda x: [v * 100 for v in range(1, x + 1)],
    )
    broadcast_r = pipefunc(output_name="r", mapspec="a[i, j*], p[k] -> r[k, i, j*]")(
        lambda a, p: p * 10 + a,
    )
    join_o = pipefunc(output_name="o", mapspec="r[k, i, j*], b[i, j*] -> o[k, i, j*]")(
        lambda r, b: r + b,
    )

    # 1. Direct join cut
    full = Pipeline([_range_from_x, make_b, broadcast_r, join_o])
    full_res = full.map({"x": [2, 0, 1], "p": [1, 2]}, parallel=False)
    sub = full.subpipeline(inputs={"r", "b"}, output_names={"o"})
    sub_res = sub.map({"r": full_res["r"].output, "b": full_res["b"].output}, parallel=False)
    assert sub_res["o"].output == full_res["o"].output
    sub_list_res = sub.map(
        {"r": full_res["r"].output, "b": full_res["b"].output.to_list()},
        parallel=False,
    )
    assert sub_list_res["o"].output == full_res["o"].output

    # 2. Multi-step join cut: r[k, i, j*] -> mid[k, i, j*], mid + b -> o
    mid_fn = pipefunc(output_name="mid", mapspec="r[k, i, j*] -> mid[k, i, j*]")(lambda r: r * 2)
    join_mid = pipefunc(output_name="o", mapspec="mid[k, i, j*], b[i, j*] -> o[k, i, j*]")(
        lambda mid, b: mid + b,
    )
    full_ms = Pipeline([_range_from_x, make_b, broadcast_r, mid_fn, join_mid])
    full_ms_res = full_ms.map({"x": [2, 0, 1], "p": [1, 2]}, parallel=False)
    sub_ms = full_ms.subpipeline(inputs={"r", "b"}, output_names={"o"})
    sub_ms_res = sub_ms.map(
        {"r": full_ms_res["r"].output, "b": full_ms_res["b"].output},
        parallel=False,
    )
    assert sub_ms_res["o"].output == full_ms_res["o"].output

    # 3. Disjoint static roots still raise incompatible parent axes
    disjoint = pipefunc(output_name="o", mapspec="a[i, j*], b[k, j*] -> o[i, k, j*]")(
        lambda a, b: a + b,
    )
    with pytest.raises(ValueError, match="incompatible parent axes"):
        Pipeline([disjoint])

    # 4. Reversed static parent order still raises incompatible parent axes
    reversed_join = pipefunc(output_name="o", mapspec="a[i, k, j*], b[k, i, j*] -> o[i, k, j*]")(
        lambda a, b: a + b,
    )
    with pytest.raises(ValueError, match="incompatible parent axes"):
        Pipeline([reversed_join])

    # 5. Runtime incompatible RaggedArrays (parent_axes=('k', 'i') vs ('i',)) still raise
    ra_ki = RaggedArray.from_nested(
        [[[1, 2], [], [3]], [[4, 5], [], [6]]],
        parent_axes=("k", "i"),
        ragged_axis="j",
    )
    ra_i = RaggedArray.from_lists([[10, 20], [], [30]], parent_axes=("i",), ragged_axis="j")
    with pytest.raises(ValueError, match="incompatible parent axes"):
        sub.map({"r": ra_ki, "b": ra_i}, parallel=False)


def test_leading_slice_mapspec_axes_and_fixed_indices() -> None:
    """Public mapspec_axes excludes None holes while internal positional helper preserves them."""
    # Regular reducer x[i, :] -> s[i] preserves exact origin/main mapspec_axes & fixed_indices
    reducer = pipefunc(output_name="s", mapspec="x[i, :] -> s[i]")(lambda x: int(np.sum(x)))
    p_reg = Pipeline([reducer])
    assert p_reg.mapspec_axes == {"x": ("i",), "s": ("i",)}
    assert ",".join(p_reg.mapspec_axes["x"]) == "i"
    assert _mapspec_axes_positional(p_reg.mapspecs()) == {"x": ("i", None), "s": ("i",)}
    res_reg = p_reg.map({"x": np.array([[1, 2], [3, 4]])}, fixed_indices={"i": 1}, parallel=False)
    assert res_reg["s"].output[1] == 7
    with pytest.raises(ValueError, match="Expected 2D"):
        p_reg.map({"x": [1, 2]}, fixed_indices={"i": 0}, parallel=False)

    # Leading slice resp[:, i, j*] -> out[i, j*] works cleanly without KeyError or None in public API
    broadcast_step = pipefunc(output_name="resp", mapspec="p[k], a[i, j*] -> resp[k, i, j*]")(
        lambda p, a: p * 10 + a,
    )
    combine_k = pipefunc(output_name="out", mapspec="resp[:, i, j*] -> out[i, j*]")(
        lambda resp: int(np.sum(resp)),
    )

    full = Pipeline([_range_from_x, broadcast_step, combine_k])
    full_res = full.map({"x": [2, 0, 1], "p": [1, 2, 3]}, parallel=False)

    sub = full.subpipeline(inputs={"resp"}, output_names={"out"})
    assert sub.mapspec_axes == {"resp": ("i", "j"), "out": ("i", "j")}
    assert ",".join(sub.mapspec_axes["resp"]) == "i,j"
    assert _mapspec_axes_positional(sub.mapspecs()) == {"resp": (None, "i", "j"), "out": ("i", "j")}

    fixed_res = sub.map(
        {"resp": full_res["resp"].output},
        fixed_indices={"i": 0},
        parallel=False,
    )
    assert fixed_res["out"].output[0].tolist() == [63, 66]


@pytest.mark.skipif(not has_adaptive, reason="adaptive not installed")
def test_adaptive_maybe_iterate_axes_leading_slice() -> None:
    """_maybe_iterate_axes uses positional axes for leading slices like x[:, j] -> y[j]."""
    from pipefunc.map.adaptive import _maybe_iterate_axes

    @pipefunc(output_name="y", mapspec="x[:, j] -> y[j]")
    def col_sum(x: np.ndarray) -> int:
        return int(np.sum(x))

    pipeline = Pipeline([col_sum])
    x = np.arange(6).reshape(2, 3)
    got = list(
        _maybe_iterate_axes(
            pipeline,
            {"x": x},
            None,
            split_independent_axes=True,
            internal_shapes=None,
        ),
    )
    assert got == [{"j": 0}, {"j": 1}, {"j": 2}]


def test_nested_pipefunc_preserves_ragged_axes() -> None:
    """NestedPipeFunc._combine_mapspecs preserves `*` ragged markers and executes end-to-end."""

    step1 = pipefunc(output_name="b", mapspec="a[i, j*] -> b[i, j*]")(lambda a: a * 10)
    step2 = pipefunc(output_name="c", mapspec="b[i, j*] -> c[i, j*]")(lambda b: b + 1)

    pipeline = Pipeline([_range_from_x, step1, step2])
    nf = pipeline.nest_funcs({"b", "c"}, new_output_name="c")
    assert str(nf.mapspec) == "a[i, j*] -> c[i, j*]"
    assert _map_dict(pipeline, {"x": [2, 0, 3]})["c"].output.to_list() == [
        [11, 21],
        [],
        [11, 21, 31],
    ]

    nf_both = NestedPipeFunc([step1, step2])
    assert str(nf_both.mapspec) == "a[i, j*] -> b[i, j*], c[i, j*]"
    res_both = _map_dict(Pipeline([_range_from_x, nf_both]), {"x": [2, 1]})
    assert (res_both["b"].output.to_list(), res_both["c"].output.to_list()) == (
        [[10, 20], [10]],
        [[11, 21], [11]],
    )

    reg_fn = pipefunc(output_name="reg", mapspec="r[i, j] -> reg[i, j]")(lambda r: r)

    with pytest.raises(ValueError, match="different ragged mappings"):
        NestedPipeFunc([step1, reg_fn])


def test_add_mapspec_axis_ragged_pipeline() -> None:
    """Pipeline.add_mapspec_axis inserts new parent axis before j* and before ragged : slices."""
    red = pipefunc(output_name="s", mapspec="b[i, :] -> s[i]")(lambda b: int(np.sum(b)))

    pipeline = Pipeline([_range_from_x, _double_a, red])
    pipeline.add_mapspec_axis("x", axis="k")

    assert str(pipeline["a"].mapspec) == "x[i, k] -> a[i, k, j*]"
    assert str(pipeline["b"].mapspec) == "a[i, k, j*] -> b[i, k, j*]"
    assert str(pipeline["s"].mapspec) == "b[i, k, :] -> s[i, k]"

    res = pipeline.map({"x": np.array([[1, 2], [3, 0]])}, parallel=False)
    assert res["a"].output.to_list() == [[[1], [1, 2]], [[1, 2, 3], []]]
    assert res["b"].output.to_list() == [[[2], [2, 4]], [[2, 4, 6], []]]
    assert res["s"].output.tolist() == [[2, 6], [12, 0]]


def test_pydantic_model_root_ragged_input() -> None:
    """Pipeline.pydantic_model() accepts nested lists and RaggedArray without np.asarray."""
    pydantic = pytest.importorskip("pydantic")

    pipeline = Pipeline([_double_a])
    Model = pipeline.pydantic_model()  # noqa: N806

    for arg in ([[1, 2], [], [3]], RaggedArray.from_lists([[1, 2], [], [3]])):
        model = Model(a=arg)
        if isinstance(arg, RaggedArray):
            assert isinstance(model.a, RaggedArray)
        dumped_json = model.model_dump_json()
        assert dumped_json == '{"a":[[1,2],[],[3]]}'
        assert pipeline.map(model, parallel=False)["b"].output.to_list() == [[2, 4], [], [6]]
        roundtripped = Model.model_validate_json(dumped_json)
        assert pipeline.map(roundtripped, parallel=False)["b"].output.to_list() == [[2, 4], [], [6]]

    with pytest.raises(pydantic.ValidationError):
        Model(a=[["not-an-int"], [3]])
    assert "a" in Model.model_json_schema()["properties"]


def test_pydantic_model_extra_axis_ragged_json_roundtrip() -> None:
    """Extra-axis ragged inputs roundtrip cleanly through Pydantic JSON serialization."""
    pytest.importorskip("pydantic")

    @pipefunc(output_name="g", mapspec="v[i, j*, k] -> g[i, j*, k]")
    def scale(v: int) -> int:
        return v * 10

    pipeline = Pipeline([scale])
    Model = pipeline.pydantic_model()  # noqa: N806
    schema = Model.model_json_schema()
    assert "v" in schema["properties"]

    ra_mixed = RaggedArray(
        np.array([[1, 2], [3, 4], [5, 6]], dtype=int),
        RaggedLayout.from_lengths(("i",), (3,), "j", [2, 0, 1]),
        logical_axes=("i", "j", "k"),
        extra_axes=("k",),
    )
    ra_empty = RaggedArray(
        np.empty((0, 2), dtype=int),
        RaggedLayout.from_lengths(("i",), (2,), "j", [0, 0]),
        logical_axes=("i", "j", "k"),
        extra_axes=("k",),
    )

    for ra in (ra_mixed, ra_empty):
        model: Any = Model(v=ra)
        assert isinstance(model.v, RaggedArray)
        roundtripped: Any = Model.model_validate_json(model.model_dump_json())
        assert isinstance(roundtripped.v, RaggedArray)
        assert roundtripped.v == ra
        assert roundtripped.v.flat_data.shape == ra.flat_data.shape
        assert roundtripped.v.logical_axes == ra.logical_axes
        assert roundtripped.v.extra_axes == ra.extra_axes
        res_direct = pipeline.map({"v": ra}, parallel=False)["g"].output
        res_rt = pipeline.map(roundtripped, parallel=False)["g"].output
        assert res_rt == res_direct


def test_pydantic_model_ragged_object_and_masked_json_roundtrip() -> None:
    """Pydantic JSON roundtrip preserves object dtype and MaskedArray data/mask."""
    pytest.importorskip("pydantic")

    # 1. Heterogeneous object extra-axis RaggedArray (v: int | str) keeps exact Python types
    @pipefunc(output_name="g", mapspec="v[i, j*, k] -> g[i, j*, k]")
    def identity_union(v: int | str) -> int | str:
        return v

    p_obj = Pipeline([identity_union])
    ModelObj = p_obj.pydantic_model()  # noqa: N806
    assert "v" in ModelObj.model_json_schema()["properties"]
    obj_flat = np.empty((2, 2), dtype=object)
    obj_flat[0, 0], obj_flat[0, 1] = 1, "blue"
    obj_flat[1, 0], obj_flat[1, 1] = 2, "red"
    ra_obj = RaggedArray(
        obj_flat,
        RaggedLayout.from_lengths(("i",), (2,), "j", [1, 1]),
        logical_axes=("i", "j", "k"),
        extra_axes=("k",),
    )
    rt_obj: Any = ModelObj.model_validate_json(ModelObj(v=ra_obj).model_dump_json())
    assert isinstance(rt_obj.v, RaggedArray)
    assert type(rt_obj.v.flat_data[0, 0]) is int
    assert type(rt_obj.v.flat_data[0, 1]) is str
    assert rt_obj.v.flat_data[0, 0] == 1
    assert rt_obj.v.flat_data[0, 1] == "blue"
    assert rt_obj.v == ra_obj

    # 2. Masked integer RaggedArray (both pure parent+ragged and extra-axis, plus empty masked)
    @pipefunc(output_name="b", mapspec="a[i, j*] -> b[i, j*]")
    def inc_int(a: int) -> int:
        return a + 1

    ModelPure = Pipeline([inc_int]).pydantic_model()  # noqa: N806
    masked_pure = RaggedArray(
        np.ma.array([10, 20, 30], mask=[False, True, False], dtype=int),
        RaggedLayout.from_lengths(("i",), (2,), "j", [2, 1]),
        logical_axes=("i", "j"),
        extra_axes=(),
    )
    rt_pure: Any = ModelPure.model_validate_json(ModelPure(a=masked_pure).model_dump_json())
    assert isinstance(rt_pure.a, RaggedArray)
    assert isinstance(rt_pure.a.flat_data, np.ma.MaskedArray)
    assert np.array_equal(np.ma.getdata(rt_pure.a.flat_data), [10, 20, 30])
    assert np.array_equal(np.ma.getmaskarray(rt_pure.a.flat_data), [False, True, False])
    assert rt_pure.a == masked_pure

    @pipefunc(output_name="g", mapspec="v[i, j*, k] -> g[i, j*, k]")
    def scale_int(v: int) -> int:
        return v * 2

    ModelExtra = Pipeline([scale_int]).pydantic_model()  # noqa: N806
    for masked_extra in (
        RaggedArray(
            np.ma.array([[1, 2], [3, 4]], mask=[[False, True], [True, False]], dtype=int),
            RaggedLayout.from_lengths(("i",), (2,), "j", [2, 0]),
            logical_axes=("i", "j", "k"),
            extra_axes=("k",),
        ),
        RaggedArray(
            np.ma.MaskedArray(np.empty((0, 2), dtype=int), mask=np.empty((0, 2), dtype=bool)),
            RaggedLayout.from_lengths(("i",), (2,), "j", [0, 0]),
            logical_axes=("i", "j", "k"),
            extra_axes=("k",),
        ),
    ):
        rt_me: Any = ModelExtra.model_validate_json(ModelExtra(v=masked_extra).model_dump_json())
        assert isinstance(rt_me.v, RaggedArray)
        assert isinstance(rt_me.v.flat_data, np.ma.MaskedArray)
        assert rt_me.v.flat_data.shape == masked_extra.flat_data.shape
        assert np.array_equal(
            np.ma.getmaskarray(rt_me.v.flat_data),
            np.ma.getmaskarray(masked_extra.flat_data),
        )
        assert rt_me.v == masked_extra


def test_pydantic_model_ragged_runtime_broadcast_and_dos_guard() -> None:
    """Pydantic JSON roundtrip handles dynamic broadcast axes and rejects huge values_shape."""
    pydantic = pytest.importorskip("pydantic")

    # 1. Runtime broadcast axis k on v[k, i, j*] -> b[k, i, j*] roundtrips dynamically
    @pipefunc(output_name="b", mapspec="v[k, i, j*] -> b[k, i, j*]")
    def add_one(v: int) -> int:
        return v + 1

    p_bcast = Pipeline([add_one])
    ModelBcast = p_bcast.pydantic_model()  # noqa: N806
    ra_bcast = RaggedArray(
        np.array([[1, 10], [2, 20], [3, 30]], dtype=int),
        RaggedLayout.from_lengths(("i",), (2,), "j", [2, 1]),
        logical_axes=("k", "i", "j"),
        extra_axes=("k",),
    )
    rt_bcast: Any = ModelBcast.model_validate_json(ModelBcast(v=ra_bcast).model_dump_json())
    assert isinstance(rt_bcast.v, RaggedArray)
    assert rt_bcast.v.parent_axes == ("i",)
    assert rt_bcast.v.extra_axes == ("k",)
    assert rt_bcast.v.total == 3
    assert rt_bcast.v == ra_bcast
    res_rt_bcast = p_bcast.map(rt_bcast, parallel=False)["b"].output
    res_direct_bcast = p_bcast.map({"v": ra_bcast}, parallel=False)["b"].output
    assert res_rt_bcast == res_direct_bcast

    # 2. Malformed huge values_shape raises ValidationError immediately without allocating memory
    for dtype in (None, "object"):
        bad_payload: dict[str, Any] = {
            "values": [],
            "values_shape": [10**9, 10**9],
            "offsets": [0, 10**9],
            "parent_shape": [1],
            "parent_axes": ["i"],
            "ragged_axis": "j",
            "logical_axes": ["i", "j", "k"],
            "extra_axes": ["k"],
        }
        if dtype is not None:
            bad_payload["dtype"] = dtype
        with pytest.raises(pydantic.ValidationError):
            ModelBcast.model_validate_json(json.dumps({"v": bad_payload}))


def test_pydantic_model_ragged_dtype_allocation_safety() -> None:
    """Pydantic ragged deserialization rejects void/subarray/structured dtypes and bounds U/S widths."""
    pydantic = pytest.importorskip("pydantic")

    @pipefunc(output_name="b", mapspec="a[i, j*] -> b[i, j*]")
    def identity(a: Any) -> Any:
        return a

    Model = Pipeline([identity]).pydantic_model()  # noqa: N806

    def _payload(
        *,
        values: list[Any],
        values_shape: list[int],
        offsets: list[int],
        dtype: str,
    ) -> dict[str, Any]:
        return {
            "a": {
                "values": values,
                "values_shape": values_shape,
                "offsets": offsets,
                "parent_shape": [1],
                "parent_axes": ["i"],
                "ragged_axis": "j",
                "logical_axes": ["i", "j"],
                "extra_axes": [],
                "dtype": dtype,
            },
        }

    # Reject subarray, void, and structured dtypes before allocating arrays
    for bad_dtype in ("(10000,10000)f8", "V1000000", "f8,i4", "[('x', 'f8')]"):
        with pytest.raises(pydantic.ValidationError):
            Model.model_validate_json(
                json.dumps(_payload(values=[1], values_shape=[1], offsets=[0, 1], dtype=bad_dtype)),
            )

    # Huge caller-controlled <U width derives minimal width from actual values (both non-empty & empty)
    rt_str: Any = Model.model_validate_json(
        json.dumps(_payload(values=["a"], values_shape=[1], offsets=[0, 1], dtype="<U100000000")),
    )
    assert isinstance(rt_str.a, RaggedArray)
    assert rt_str.a.flat_data.dtype.kind == "U"
    assert rt_str.a.flat_data.dtype.itemsize <= 4
    assert rt_str.a.flat_data.tolist() == ["a"]

    rt_str_empty: Any = Model.model_validate_json(
        json.dumps(_payload(values=[], values_shape=[0], offsets=[0, 0], dtype="<U100000000")),
    )
    assert isinstance(rt_str_empty.a, RaggedArray)
    assert rt_str_empty.a.flat_data.dtype.kind == "U"
    assert rt_str_empty.a.flat_data.dtype.itemsize <= 4
    assert rt_str_empty.a.flat_data.shape == (0,)

    # Same safety for huge caller-controlled |S width
    rt_bytes: Any = Model.model_validate_json(
        json.dumps(_payload(values=["a"], values_shape=[1], offsets=[0, 1], dtype="|S100000000")),
    )
    assert isinstance(rt_bytes.a, RaggedArray)
    assert rt_bytes.a.flat_data.dtype.kind == "S"
    assert rt_bytes.a.flat_data.dtype.itemsize == 1
    assert rt_bytes.a.flat_data.tolist() == [b"a"]

    rt_bytes_empty: Any = Model.model_validate_json(
        json.dumps(_payload(values=[], values_shape=[0], offsets=[0, 0], dtype="|S100000000")),
    )
    assert isinstance(rt_bytes_empty.a, RaggedArray)
    assert rt_bytes_empty.a.flat_data.dtype.kind == "S"
    assert rt_bytes_empty.a.flat_data.dtype.itemsize == 1
    assert rt_bytes_empty.a.flat_data.shape == (0,)


def test_pydantic_model_ragged_computed_parents_roundtrip() -> None:
    """Partial-run RaggedArray preserves computed_parents across JSON roundtrip and downstream join."""
    pydantic = pytest.importorskip("pydantic")

    # Produce a partial-run RaggedArray via fixed_indices={"i": 0} on a 2-parent input
    prod_a = Pipeline([_range_from_x])
    partial_a = prod_a.map({"x": [2, 3]}, fixed_indices={"i": 0}, parallel=False)["a"].output
    assert isinstance(partial_a, RaggedArray)
    assert partial_a.layout.computed_parents == (0,)
    assert partial_a.parent_shape == (2,)

    full_b = RaggedArray.from_lists([[10, 20], [30, 40, 50]], parent_axes=("i",), ragged_axis="j")

    @pipefunc(output_name="out", mapspec="a[i, j*], b[i, j*] -> out[i, j*]")
    def add_pair(a: int, b: int) -> int:
        return a + b

    downstream = Pipeline([add_pair])
    Model = downstream.pydantic_model()  # noqa: N806
    dumped = Model(a=partial_a, b=full_b).model_dump_json()
    rt: Any = Model.model_validate_json(dumped)
    assert isinstance(rt.a, RaggedArray)
    assert rt.a.layout.computed_parents == (0,)
    assert rt.a == partial_a

    # Joins cleanly with full sibling RaggedArray in downstream run
    res_rt = downstream.map(rt, parallel=False)["out"].output
    res_direct = downstream.map({"a": partial_a, "b": full_b}, parallel=False)["out"].output
    assert res_rt == res_direct
    assert res_rt.layout.computed_parents == (0,)
    assert res_rt[0].tolist() == [11, 22]

    # Reject out-of-bounds, duplicate, or unsorted computed_parents before allocation
    for bad_cp in ([2], [-1], [0, 0], [1, 0]):
        bad_payload = {
            "a": {
                "values": [],
                "values_shape": [10**9],
                "offsets": [0, 10**9, 10**9],
                "parent_shape": [2],
                "parent_axes": ["i"],
                "ragged_axis": "j",
                "logical_axes": ["i", "j"],
                "extra_axes": [],
                "computed_parents": bad_cp,
            },
            "b": [[1], [2]],
        }
        with pytest.raises(pydantic.ValidationError):
            Model.model_validate_json(json.dumps(bad_payload))


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("return_results", [True, False])
def test_slurm_routed_chunk_order_sync_and_async(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    return_results: bool,
) -> None:
    """Slurm error-routing placing local error index 1 before valid index 0 preserves CSR order."""
    from pipefunc.map import _run as run_mod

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
    run_folder = tmp_path / f"{mode}_{return_results}"

    with ThreadPoolExecutor(max_workers=2) as executor:
        kw: dict[str, Any] = {
            "run_folder": run_folder,
            "storage": "dict" if return_results else "file_array",
            "executor": executor,
            "return_results": return_results,
            "error_handling": "continue",
        }

        async def _run_async() -> Any:
            return await pipeline.map_async({"x": [1, -1]}, **kw).task

        res = pipeline.map({"x": [1, -1]}, **kw) if mode == "sync" else asyncio.run(_run_async())

    a_out = res["a"].output if return_results else load_outputs("a", run_folder=run_folder)
    assert isinstance(a_out, RaggedArray)
    assert a_out.offsets.tolist() == [0, 3, 4]
    assert a_out.layout.error_parents == (1,)
    assert a_out[0].tolist() == [10, 11, 12]
    assert isinstance(a_out[1], PropagatedErrorSnapshot)


def test_slurm_callable_resources_and_large_ragged_input_to_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slurm callable resources and large-input FileValue spilling work for ragged steps."""
    from pipefunc.map import _run_info as run_info_mod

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
    chunks_ra, emb_ra = res["chunks"].output, res["emb"].output
    assert prod.mapspec is not None
    assert cons.mapspec is not None
    assert red.mapspec is not None
    rmeta = analyze_ragged_mapspecs(pipeline.mapspecs())

    def _check(
        runner: Any,
        pf: Any,
        mode: str,
        checks: list[tuple[int, int]],
        *,
        plan_extra: dict[str, Any] | None = None,
        **kw: Any,
    ) -> None:
        plan_kw: dict[str, Any] = {
            "mode": mode,
            "in_ragged_layouts": {},
            "in_ragged_meta": {},
            "external_axes": ("i",),
            "external_shape": (2,),
            **(plan_extra or {}),
        }
        part: Any = functools.partial(
            runner,
            func=pf,
            select_plan=_RaggedSelectionPlan(mapspec=pf.mapspec, **plan_kw),
            error_handling="raise",
            **kw,
        )
        for idx, cpus in checks:
            assert _resources_from_process_index(part, idx) == Resources(cpus=cpus)

    _check(
        _run_ragged_producer_iteration,
        prod,
        "producer",
        [(0, 2), (1, 3)],
        kwargs={"x": np.array([2, 3])},
        staging_dir=None,
    )
    _check(
        _run_ragged_consumer_iteration,
        cons,
        "consumer",
        [(1, 2), (4, 3)],
        plan_extra={
            "in_ragged_layouts": {"chunks": chunks_ra.layout},
            "in_ragged_meta": rmeta,
            "external_axes": (),
            "external_shape": (chunks_ra.total,),
            "out_layout": chunks_ra.layout,
            "extra_external_axes": (),
        },
        kwargs={"chunks": chunks_ra},
        arrays=[],
    )
    _check(
        _run_iteration_and_process,
        red,
        "reducer",
        [(0, 3), (1, 4)],
        plan_extra={"in_ragged_layouts": {"emb": emb_ra.layout}, "in_ragged_meta": rmeta},
        kwargs={"emb": emb_ra},
        shape=(2,),
        shape_mask=(True,),
        arrays=[],
    )

    # Large RaggedArray input spills via FileValue instead of FileArray and executes end-to-end
    @pipefunc(output_name="out", mapspec="chunks[i, j*] -> out[i, j*]", resources_scope="element")
    def inc_chunk(chunks: int) -> int:
        return chunks + 1

    p_root = Pipeline([inc_chunk])
    monkeypatch.setattr(run_info_mod, "_MAX_SIZE_BYTES_INPUT", 1)
    monkeypatch.setattr(run_info_mod, "is_slurm_executor", lambda _ex: True)
    spilled: dict[str, Any] = {"chunks": RaggedArray.from_lists([[1, 2], [], [3, 4, 5]])}
    with pytest.warns(UserWarning, match="too large"):
        run_info_mod._maybe_inputs_to_disk_for_slurm(
            p_root,
            spilled,
            tmp_path,
            executor={"": object()},  # type: ignore[dict-item]
        )
    assert isinstance(spilled["chunks"], FileValue)
    assert p_root.map(spilled, run_folder=tmp_path / "run", parallel=False)[
        "out"
    ].output.to_list() == [[2, 3], [], [4, 5, 6]]


# ---------------------------------------------------------------------------
# Coverage for validation, coercion, mapspec, pydantic, and runtime edge cases
# ---------------------------------------------------------------------------


def test_add_mapspec_axis_on_ragged_root() -> None:
    """add_mapspec_axis on a ragged root inserts before j* and into non-mapspec siblings."""

    @pipefunc(output_name="y", mapspec="r[i, j*] -> y[i, j*]")
    def consume(r: int) -> int:
        return r + 1

    @pipefunc(output_name="z")
    def whole(y: Any) -> int:
        return len(y)

    pipeline = Pipeline([consume, whole])
    pipeline.add_mapspec_axis("r", axis="k")
    assert str(pipeline["y"].mapspec) == "r[i, k, j*] -> y[i, k, j*]"
    assert str(pipeline["z"].mapspec) == "y[:, k, :] -> z[k]"


def test_fixed_indices_with_fully_sliced_input() -> None:
    """_validate_fixed_indices skips regular inputs whose axes are all ':'."""

    @pipefunc(output_name="y", mapspec="x[i], a[:] -> y[i]")
    def combine(x: int, a: list[int]) -> int:
        return x + sum(a)

    res = _map_dict(Pipeline([combine]), {"x": [1, 2], "a": [10, 20]}, fixed_indices={"i": 0})
    assert res["y"].output[0] == 31


def test_pydantic_ragged_payload_types_and_validation() -> None:
    """Pydantic ragged payload handles bool/bytes/object leaves and rejects invalid payloads."""
    pydantic = pytest.importorskip("pydantic")

    @pipefunc(output_name="out", mapspec="r[i, j*] -> out[i, j*]")
    def identity(r: Any) -> Any:
        return r

    model = Pipeline([identity]).pydantic_model()
    base: dict[str, Any] = {
        "values": [1, 2],
        "values_shape": (2,),
        "offsets": [0, 1, 2],
        "parent_shape": (2,),
        "parent_axes": ("i",),
        "ragged_axis": "j",
        "logical_axes": ("i", "j"),
        "extra_axes": (),
        "dtype": None,
        "mask": None,
        "computed_parents": None,
    }

    # Valid leaf kinds: bool, bytes, and other (dict/None)
    for values, expected_dtype in [
        ([True, False], np.dtype(bool)),
        ([b"a", b"b"], np.dtype("S1")),
        ([{"a": 1}, None], np.dtype(object)),
    ]:
        parsed = model.model_validate({"r": {**base, "values": values}})
        assert isinstance(parsed.r, RaggedArray)
        assert parsed.r.flat_data.dtype == expected_dtype

    invalid_overrides: list[tuple[dict[str, Any], str]] = [
        ({"mask": [1, 0]}, "entries must be booleans"),
        ({"parent_axes": (), "parent_shape": ()}, "must be non-empty and match"),
        ({"parent_shape": (-1,)}, "non-negative integers"),
        ({"logical_axes": ("i", "j", "k")}, "Expected `logical_axes` of length 2"),
        ({"extra_axes": ("x",)}, "must partition `logical_axes`"),
        ({"logical_axes": ("j", "i")}, "must precede `ragged_axis`"),
        ({"values_shape": (2, 1)}, "Expected `values_shape` of rank 1"),
        ({"values_shape": (-1,)}, "non-negative integers"),
        ({"offsets": [1, 2, 3]}, "starting at 0"),
        ({"offsets": [0, 2, 1]}, "monotonically non-decreasing"),
        ({"offsets": [0, 1, 3]}, r"must match `values_shape\[0\]`"),
        ({"values": [[1, 2], [3, 4]], "dtype": "int64"}, "does not match `values_shape`"),
    ]
    for override, match in invalid_overrides:
        with pytest.raises(pydantic.ValidationError, match=match):
            model.model_validate({"r": {**base, **override}})


@pytest.mark.parametrize(
    ("spec_str", "match"),
    [
        ("a[i, j*], b[i, j] -> c[i, j*]", r"must be indexed as 'j\*'"),
        ("a[i, j*] -> c[i, j*], d[i, k, j*]", "identical indices"),
        ("a[i, j*], b[k] -> c[i, j*]", "do not appear in the output"),
        ("x[i, j] -> y[i, j*]", "cannot match regular input axis"),
        ("a[:] -> y[i, j*]", "requires at least one regular parent axis"),
        ("x[i], z[k] -> a[i, k, j*], b[k, i, j*]", "All ragged output arrays must have identical"),
        ("x[i] -> y[j*]", "at least one regular parent axis"),
        ("x[i], z[k] -> y[i, k, j*], meta[i]", "must match parent axes"),
        ("x[i], z[k] -> y[i, j*]", "do not appear in the output"),
        ("x[i, 1*] -> y[i, 1*]", "not a valid Python identifier"),
        ("x[i, i*] -> y[i, i*]", "Duplicate ragged axis"),
        ("x[i*, i] -> y[i*, i]", "Duplicate ragged axis"),
    ],
)
def test_mapspec_ragged_validation_errors(spec_str: str, match: str) -> None:
    """MapSpec rejects malformed ragged producer/consumer syntax and axis configurations."""
    with pytest.raises(ValueError, match=match):
        MapSpec.from_string(spec_str)


def test_arrayspec_and_analyze_ragged_mapspecs_edge_cases() -> None:
    """ArraySpec normalization and analyze_ragged_mapspecs handle all edge/error cases."""
    from pipefunc.map._mapspec import ArraySpec

    spec = ArraySpec("x", ("i", "j"), ragged_axes={"j"})  # type: ignore[arg-type]
    assert spec.ragged_axes == frozenset({"j"})
    with pytest.raises(ValueError, match="not present in axes"):
        ArraySpec("x", ("i", "j"), ragged_axes=frozenset({"k"}))
    with pytest.raises(ValueError, match="requires at least one regular parent axis"):
        MapSpec(
            inputs=(ArraySpec("x", ("i",)),),
            outputs=(ArraySpec("y", ("j", "j"), frozenset({"j"})),),
        )

    ra2 = RaggedArray.from_lists([[1, 2], [3]])
    ra3 = RaggedArray(
        np.arange(6).reshape(3, 2),
        ra2.layout,
        logical_axes=("i", "j", "__ragged_axis_2"),
        extra_axes=("__ragged_axis_2",),
    )

    # Runtime root rank mismatch and ragged-axis position mismatch
    ms3 = MapSpec.from_string("r[i, k, j*] -> y[i, k, j*]")
    with pytest.raises(ValueError, match="has rank 2, but"):
        analyze_ragged_mapspecs([ms3], root_ragged_inputs={"r": ra2})
    ra3_wrong_pos = RaggedArray(
        np.arange(6).reshape(3, 2),
        ra2.layout,
        logical_axes=("i", "j", "k"),
        extra_axes=("k",),
    )
    with pytest.raises(ValueError, match="has ragged axis at dimension 1"):
        analyze_ragged_mapspecs([ms3], root_ragged_inputs={"r": ra3_wrong_pos})

    # Runtime root axis name collision disambiguation loop
    ms_col = MapSpec.from_string("r[__ragged_axis_2, b*, :] -> y[__ragged_axis_2, b*]")
    meta_col = analyze_ragged_mapspecs([ms_col], root_ragged_inputs={"r": ra3})
    assert meta_col["r"].logical_axes == ("__ragged_axis_2", "b", "___ragged_axis_2")

    # Runtime root skipped when already in produced_names; standalone root without specs
    assert analyze_ragged_mapspecs([], produced_names={"r"}, root_ragged_inputs={"r": ra2}) == {}
    meta_nospec = analyze_ragged_mapspecs([], root_ragged_inputs={"r": ra2})
    assert meta_nospec["r"].logical_axes == ra2.logical_axes

    # End-to-end pipeline with non-mapspec function consuming a root RaggedArray
    @pipefunc(output_name="n")
    def count_total(r: RaggedArray) -> int:
        return r.total

    assert _map_dict(Pipeline([count_total]), {"r": ra2})["n"].output == 3

    # Static root unnamed axis disambiguation loop
    ms_unnamed = MapSpec.from_string("r[__unnamed_2, j*, :] -> y[__unnamed_2, j*]")
    meta_unnamed = analyze_ragged_mapspecs([ms_unnamed])
    assert meta_unnamed["r"].logical_axes == ("__unnamed_2", "j", "___unnamed_2")

    # Static root with all leading dims sliced across two consumers
    with pytest.raises(ValueError, match="Column slicing across ragged axis"):
        analyze_ragged_mapspecs(
            [
                MapSpec.from_string("r[i, :, j*] -> y[i, j*]"),
                MapSpec.from_string("r[:, k, j*] -> z[k, j*]"),
            ],
        )

    # Static root component alongside independent producer+consumer component
    meta_mixed = analyze_ragged_mapspecs(
        [
            MapSpec.from_string("r[i, j*] -> y[i, j*]"),
            MapSpec.from_string("x[a] -> p[a, b*]"),
            MapSpec.from_string("p[a, b*] -> q[a, b*]"),
        ],
    )
    assert meta_mixed["r"].parent_axes == ("i",)
    assert meta_mixed["q"].parent_axes == ("a",)

    # Produced ragged array re-indexed with '*' at wrong dimension position
    @pipefunc(output_name="p", mapspec="x[i] -> p[i, j*]")
    def prod_p(x: int) -> list[int]:
        return [x]

    @pipefunc(output_name="q", mapspec="p[i, j*], y[k] -> q[i, j*, k]")
    def make_q(p: int, y: int) -> int:
        return p + y

    @pipefunc(output_name="out", mapspec="q[i, :, k*] -> out[i, k*]")
    def bad_q(q: Any) -> Any:
        return q

    with pytest.raises(ValueError, match=r"marks axis 'k\*' at dimension 2"):
        Pipeline([prod_p, make_q, bad_q])


def test_ragged_layout_edge_cases() -> None:
    """Validate RaggedLayout error guards, slicing, and join mismatches."""
    from pipefunc.map._ragged import join_ragged_layouts

    # validate_ragged_row accepts 1-D+ numpy arrays
    assert validate_ragged_row(np.array([1, 2, 3]), "r") == [1, 2, 3]

    # RaggedLayout validation errors
    layout_errors: list[tuple[dict[str, Any], str]] = [
        ({"parent_axes": (), "parent_shape": (), "offsets": [0]}, "at least one parent axis"),
        ({"parent_axes": ("i", "k"), "parent_shape": (2,), "offsets": [0, 1, 2]}, "must match"),
        ({"parent_shape": (-1,), "offsets": [0]}, "non-negative integers"),
        ({"parent_shape": (True,), "offsets": [0, 1]}, "non-negative integers"),
        ({"offsets": [0, 1]}, "1-D with length 3"),
        ({"offsets": [1, 2, 3]}, r"`offsets\[0\]` must be 0"),
        ({"error_parents": (5,)}, "Error parent index 5 out of bounds"),
        ({"offsets": [0, 2, 3], "error_parents": (0,)}, "occupy exactly 1 flat slot"),
        ({"computed_parents": (5,)}, "Computed parent index 5 out of bounds"),
    ]
    for kwargs, match in layout_errors:
        params: dict[str, Any] = {
            "parent_axes": ("i",),
            "parent_shape": (2,),
            "ragged_axis": "j",
            "offsets": np.array([0, 1, 2], dtype=np.int64),
        }
        params.update(kwargs)
        with pytest.raises(ValueError, match=match):
            RaggedLayout(**params)

    layout = RaggedLayout.from_lengths(("i",), (2,), "j", [2, 1])
    with pytest.raises(IndexError, match="out of bounds"):
        layout.flat_parent_for_flat(-1)
    with pytest.raises(IndexError, match="out of bounds"):
        layout.flat_parent_for_flat(layout.total)
    with pytest.raises(ValueError, match="Expected 2 parent axes"):
        layout.rebind_axes(("i", "k"), "j")

    # slice_parents preserves or clears computed_parents
    partial = RaggedLayout(
        ("i",),
        (2,),
        "j",
        np.array([0, 2, 2], dtype=np.int64),
        computed_parents=(0,),
    )
    sub_full, _ = partial.slice_parents((slice(0, 1),))
    assert sub_full.computed_parents is None
    sub_partial, _ = partial.slice_parents((slice(None),))
    assert sub_partial.computed_parents == (0,)

    # join_ragged_layouts mismatches
    other_shape = RaggedLayout.from_lengths(("i",), (3,), "j", [1, 1, 1])
    other_lens = RaggedLayout.from_lengths(("i",), (2,), "j", [1, 2])
    with pytest.raises(ValueError, match="incompatible parent shapes"):
        join_ragged_layouts(
            ["a", "b"],
            [layout, other_shape],
            parent_axes=("i",),
            ragged_axis="j",
            context="ctx",
        )
    with pytest.raises(ValueError, match="incompatible ragged layouts"):
        join_ragged_layouts(
            ["a", "b"],
            [layout, other_lens],
            parent_axes=("i",),
            ragged_axis="j",
            context="ctx",
        )


def test_ragged_array_construction_and_from_nested() -> None:
    """Validate RaggedArray construction errors, from_nested, and contains_error."""

    layout = RaggedLayout.from_lengths(("i",), (2,), "j", [2, 1])

    # RaggedArray construction errors and list coercion
    coerced = RaggedArray([10, 20, 30], layout)  # type: ignore[arg-type]
    assert coerced.flat_data.dtype == object
    with pytest.raises(ValueError, match="at least 1-D"):
        RaggedArray(np.array(5), layout)
    with pytest.raises(ValueError, match=r"`flat_data.shape\[0\]`"):
        RaggedArray(np.array([1, 2]), layout)
    with pytest.raises(ValueError, match="`extra_axes` length"):
        RaggedArray(np.array([1, 2, 3]), layout, extra_axes=("k",))
    with pytest.raises(ValueError, match="must permute"):
        RaggedArray(np.array([1, 2, 3]), layout, logical_axes=("i", "z"))

    # from_nested edge/error cases
    with pytest.raises(ValueError, match="at least one parent axis"):
        RaggedArray.from_nested([[1]], parent_axes=(), ragged_axis="j")
    with pytest.raises(TypeError, match="Expected nested sequence"):
        RaggedArray.from_nested("abc", parent_axes=("i",), ragged_axis="j")
    with pytest.raises(TypeError, match="0-D numpy array"):
        RaggedArray.from_nested(np.array(5), parent_axes=("i",), ragged_axis="j")
    empty_2d = RaggedArray.from_nested([], parent_axes=("i", "k"), ragged_axis="j")
    assert empty_2d.shape == (0, 0, None)
    with pytest.raises(ValueError, match="Inconsistent parent dimensions"):
        RaggedArray.from_nested([[[1], [2]], [[3]]], parent_axes=("i", "k"), ragged_axis="j")

    # contains_error on numeric dtype
    num_ra = RaggedArray(np.array([1, 2, 3]), layout)
    assert not num_ra.contains_error
    ra_e2 = RaggedArray(np.zeros((3, 2)), layout, extra_axes=("k",))
    ra_e3 = RaggedArray(np.zeros((3, 3)), layout, extra_axes=("k",))
    assert ra_e2 != ra_e3


def test_ragged_array_equality_and_error_indexing() -> None:
    """Validate RaggedArray equality edge cases and multi-extra-axis error indexing."""
    from pipefunc.exceptions import ErrorSnapshot

    layout = RaggedLayout.from_lengths(("i",), (2,), "j", [2, 1])
    num_ra = RaggedArray(np.array([1, 2, 3]), layout)

    # Equality: shape mismatch, masked mask mismatch, nested ndarray vs ndarray/scalar
    ra_2d_extra = RaggedArray(np.arange(6).reshape(3, 2), layout, extra_axes=("k",))
    assert num_ra != ra_2d_extra
    ma1 = RaggedArray(np.ma.MaskedArray([1, 2, 3], mask=[True, False, False]), layout)
    ma2 = RaggedArray(np.ma.MaskedArray([1, 2, 3], mask=[False, True, False]), layout)
    assert ma1 != ma2
    obj_a = np.empty(3, dtype=object)
    obj_a[:] = [np.array([1, 2]), 5, np.array([3])]
    obj_b = np.empty(3, dtype=object)
    obj_b[:] = [np.array([1, 2]), 5, np.array([3])]
    obj_c = np.empty(3, dtype=object)
    obj_c[:] = [99, 5, np.array([3])]
    assert RaggedArray(obj_a, layout) == RaggedArray(obj_b, layout)
    assert RaggedArray(obj_a, layout) != RaggedArray(obj_c, layout)

    # Error parent with permuted 2 extra axes transposes error ndarray on indexing,
    # and slicing ragged axis preserves error parent
    err = ErrorSnapshot(lambda: None, ValueError("boom"), (), {})
    err_layout = RaggedLayout.from_lengths(("i",), (2,), "j", [1, 2], error_parents=(0,))
    err_flat = np.empty((3, 2, 3), dtype=object)
    err_flat[0] = np.arange(6).reshape(2, 3)
    err_flat[1:] = 7
    err_ra = RaggedArray(
        err_flat,
        err_layout,
        logical_axes=("i", "j", "m", "k"),
        extra_axes=("k", "m"),
    )
    assert err_ra[0].shape == (3, 2)
    np.testing.assert_array_equal(err_ra[0], np.arange(6).reshape(2, 3).T)

    err_ra_1d = RaggedArray(np.array([err, 10, 20], dtype=object), err_layout)
    sliced_err = err_ra_1d[:, :1]
    assert sliced_err.layout.error_parents == (0,)
    assert sliced_err[0] is err
    assert sliced_err[1].tolist() == [10]


def test_shapes_coercion_and_non_mapspec_input_edge_cases() -> None:
    """Cover extract_root_ragged_inputs, _coerce_root_ragged_input, rank check, and non-mapspec input."""
    from pipefunc.map._mapspec import RaggedArrayMeta
    from pipefunc.map._shapes import (
        _coerce_root_ragged_input,
        extract_root_ragged_inputs,
        resolve_axis_in_mapspec,
    )

    assert resolve_axis_in_mapspec(MapSpec.from_string("x[i] -> y[i]"), "i", {}) == "?"

    ra = RaggedArray.from_lists([[1, 2], [3]])
    assert extract_root_ragged_inputs(["a", "missing"], {"a": ra}) == {"a": ra}

    meta_2p = RaggedArrayMeta("r", ("i", "k"), "j", (), (), ("i", "k", "j"))
    meta_1e = RaggedArrayMeta("r", ("i",), "j", ("k",), (), ("i", "j", "k"))
    meta_lead_e = RaggedArrayMeta("r", ("i",), "j", ("k",), (), ("k", "i", "j"))
    meta_swap_e = RaggedArrayMeta("r", ("i",), "j", ("m", "k"), (), ("i", "j", "m", "k"))

    with pytest.raises(ValueError, match="expected 2 parent dim"):
        _coerce_root_ragged_input(ra, meta_2p)
    with pytest.raises(ValueError, match="expected 1 extra dim"):
        _coerce_root_ragged_input(ra, meta_1e)

    ra_with_e = RaggedArray(
        np.arange(6).reshape(3, 2),
        ra.layout,
        logical_axes=("i", "j", "k"),
        extra_axes=("k",),
    )
    with pytest.raises(ValueError, match="has ragged axis at dimension 1"):
        _coerce_root_ragged_input(ra_with_e, meta_lead_e)

    ra_lead_e = RaggedArray(
        np.arange(6).reshape(3, 2),
        ra.layout,
        logical_axes=("k", "i", "j"),
        extra_axes=("k",),
    )
    meta_parent_pos = RaggedArrayMeta("r", ("i",), "j", ("k",), (), ("i", "k", "j"))
    with pytest.raises(ValueError, match=r"has parent axis\(es\) at dimension\(s\)"):
        _coerce_root_ragged_input(ra_lead_e, meta_parent_pos)

    # Transpose when extra_axes positions differ from meta
    ra_two_e = RaggedArray(
        np.arange(18).reshape(3, 2, 3),
        ra.layout,
        logical_axes=("i", "j", "m", "k"),
        extra_axes=("k", "m"),
    )
    transposed = _coerce_root_ragged_input(ra_two_e, meta_swap_e)
    assert transposed.flat_data.shape == (3, 3, 2)
    np.testing.assert_array_equal(transposed.flat_data, np.transpose(ra_two_e.flat_data, (0, 2, 1)))

    # Plain nested list rejected when trailing extra axes exist
    @pipefunc(output_name="out", mapspec="r[i, j*, k] -> out[i, j*, k]")
    def use_extra(r: int) -> int:
        return r

    with pytest.raises(TypeError, match="has extra axes"):
        _map_dict(Pipeline([use_extra]), {"r": [[[1, 2], [3, 4]]]})

    # Input rank mismatch in ragged mapspec
    @pipefunc(output_name="out", mapspec="x[i, k] -> out[i, k, j*]")
    def prod_2d(x: int) -> list[int]:
        return [x]

    with pytest.raises(ValueError, match="Expecting array of rank 2"):
        _map_dict(Pipeline([prod_2d]), {"x": np.array([1, 2])})

    # Non-mapspec 2-D output feeding a ragged producer and regular sibling
    @pipefunc(output_name="arr")
    def make_arr() -> np.ndarray:
        return np.array([[1, 2, 3], [4, 5, 6]])

    @pipefunc(output_name="rows", mapspec="arr[i] -> rows[i, j*]")
    def split_row(arr: np.ndarray) -> list[int]:
        return arr.tolist()

    @pipefunc(output_name="sums", mapspec="arr[i] -> sums[i]")
    def sum_row(arr: np.ndarray) -> int:
        return int(arr.sum())

    res = _map_dict(Pipeline([make_arr, split_row, sum_row]), {})
    assert res["rows"].output.to_list() == [[1, 2, 3], [4, 5, 6]]
    assert res["sums"].output.tolist() == [6, 15]


def test_ragged_selection_plan_and_map_error_scan() -> None:
    """Cover selection plan unpickling, map-scoped error scanning, and multi-axis extra slicing."""
    from pipefunc.map._run_ragged import _RaggedSelectionPlan

    # 1. _RaggedSelectionPlan __setstate__ restores empty _cache
    layout = RaggedLayout.from_lengths(("i",), (2,), "j", [1, 2])
    plan = _RaggedSelectionPlan(
        mode="producer",
        mapspec=MapSpec.from_string("x[i] -> y[i, j*]"),
        in_ragged_layouts={},
        in_ragged_meta={},
        external_axes=("i",),
        external_shape=(2,),
    )
    plan._cache[("flat", "x")] = np.array([1])
    restored = cloudpickle.loads(cloudpickle.dumps(plan))
    assert restored._cache == {}

    # 2. _scan_ragged_map_error_info: both normal and ephemeral-error branches
    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def mk(x: int) -> list[int]:
        return list(range(x))

    @pipefunc(output_name="dyn", mapspec="chunks[i, j*] -> dyn[i, j*, k]", internal_shape=("?",))
    def all_fail_dyn(chunks: int) -> list[int]:
        msg = f"fail {chunks}"
        raise ValueError(msg)

    @pipefunc(
        output_name="ok_out",
        mapspec="chunks[i, j*] -> ok_out[i, j*]",
        resources=lambda _kw: Resources(cpus=1),
        resources_scope="map",
    )
    def map_res_ok(chunks: int) -> int:
        return chunks + 1

    @pipefunc(
        output_name="ephem_out",
        mapspec="dyn[i, j*, :] -> ephem_out[i, j*]",
        resources=lambda _kw: Resources(cpus=1),
        resources_scope="map",
    )
    def map_res_ephem(dyn: Any) -> Any:
        return dyn

    res_err_scan = _map_dict(
        Pipeline([mk, all_fail_dyn, map_res_ok, map_res_ephem]),
        {"x": [1, 1]},
        error_handling="continue",
    )
    assert res_err_scan["ok_out"].output.to_list() == [[1], [1]]
    assert all(
        isinstance(v, PropagatedErrorSnapshot) for v in res_err_scan["ephem_out"].output.flat_data
    )

    # 3. _select_ragged_element_input with >1 sliced extra axes (transposed logical order)
    ra_4d = RaggedArray(
        np.arange(18).reshape(3, 2, 3),
        layout,
        logical_axes=("i", "k", "j", "m"),
        extra_axes=("m", "k"),
    )

    @pipefunc(output_name="mat", mapspec="r[i, :, j*, :] -> mat[i, j*]")
    def inspect_mat(r: np.ndarray) -> tuple[int, ...]:
        return r.shape

    res_4d = _map_dict(Pipeline([inspect_mat]), {"r": ra_4d})
    assert res_4d["mat"].output.to_list() == [[(3, 2)], [(3, 2), (3, 2)]]


def test_ragged_error_slicing_and_multi_output_validation() -> None:
    """Cover single/multi-parent error slicing and multi-output error row validation."""
    from pipefunc.exceptions import ErrorSnapshot

    # 1. _slice_single_parent_ragged error branches:
    #    (a) root RaggedArray with error parent
    err = ErrorSnapshot(lambda: None, ValueError("root err"), (), {})
    err_layout = RaggedLayout.from_lengths(("i",), (2,), "j", [1, 2], error_parents=(0,))
    err_ra = RaggedArray(np.array([err, 10, 20], dtype=object), err_layout)

    @pipefunc(output_name="s", mapspec="r[i, :] -> s[i]")
    def red_root(r: np.ndarray) -> int:
        return int(np.sum(r))

    res_root_err = _map_dict(Pipeline([red_root]), {"r": err_ra}, error_handling="continue")
    assert isinstance(res_root_err["s"].output[0], PropagatedErrorSnapshot)
    assert res_root_err["s"].output[1] == 30

    #    (b) unresolved all-error dynamic StorageBase + resolved multi-dim StorageBase error unwrap
    @pipefunc(output_name="p_err", mapspec="x[i] -> p_err[i, j*]")
    def prod_err(x: int) -> list[int]:
        if x < 0:
            msg = "bad parent"
            raise ValueError(msg)
        return [x]

    @pipefunc(output_name="c_dyn", mapspec="p_err[i, j*] -> c_dyn[i, j*, k]", internal_shape=("?",))
    def cons_dyn_fail(p_err: int) -> list[int]:
        msg = f"fail {p_err}"
        raise ValueError(msg)

    @pipefunc(output_name="c_fix", mapspec="p_err[i, j*] -> c_fix[i, j*, m]", internal_shape=(2,))
    def cons_fix(p_err: int) -> list[int]:
        return [p_err, p_err + 1]

    @pipefunc(output_name="r_dyn", mapspec="c_dyn[i, :, :] -> r_dyn[i]")
    def red_dyn(c_dyn: Any) -> int:
        return 0

    @pipefunc(output_name="r_fix", mapspec="c_fix[i, :, :] -> r_fix[i]")
    def red_fix(c_fix: np.ndarray) -> int:
        return int(np.sum(c_fix))

    res_slice_err = _map_dict(
        Pipeline([prod_err, cons_dyn_fail, cons_fix, red_dyn, red_fix]),
        {"x": [-1, 2]},
        error_handling="continue",
    )
    assert isinstance(res_slice_err["r_dyn"].output[0], PropagatedErrorSnapshot)
    assert isinstance(res_slice_err["r_fix"].output[0], PropagatedErrorSnapshot)
    assert res_slice_err["r_fix"].output[1] == 5

    # 5. _slice_multi_parent_ragged: root RaggedArray + empty StorageBase selection
    ra_2d_p = RaggedArray.from_nested(
        [[[1, 2], [3]], [[4], []]],
        parent_axes=("i", "k"),
        ragged_axis="j",
    )

    @pipefunc(output_name="mp", mapspec="r[i, :, :] -> mp[i]")
    def red_mp_root(r: RaggedArray) -> list[Any]:
        return r.to_list()

    res_mp_root = _map_dict(Pipeline([red_mp_root]), {"r": ra_2d_p})
    assert res_mp_root["mp"].output.tolist() == [[[1, 2], [3]], [[4], []]]

    @pipefunc(output_name="p2", mapspec="x[i, k] -> p2[i, k, j*]")
    def prod_2d_empty(x: int) -> list[int]:
        return list(range(x))

    @pipefunc(output_name="mp2", mapspec="p2[i, :, :] -> mp2[i]")
    def red_mp_empty(p2: RaggedArray) -> int:
        return p2.total

    res_mp_empty = _map_dict(
        Pipeline([prod_2d_empty, red_mp_empty]),
        {"x": np.array([[0, 0], [1, 2]])},
    )
    assert res_mp_empty["mp2"].output.tolist() == [0, 3]

    # 6. _validate_multi_ragged_rows with error output + non-error sibling output
    @pipefunc(
        output_name=("a", "b"),
        mapspec="x[i] -> a[i, j*], b[i, j*]",
        output_picker=lambda r, n: r[n],
    )
    def multi_err(x: int) -> dict[str, Any]:
        if x < 0:
            return {"a": err, "b": [1, 2]}
        return {"a": [x], "b": [x * 10]}

    res_multi_err = _map_dict(Pipeline([multi_err]), {"x": [-1, 2]}, error_handling="continue")
    assert res_multi_err["a"].output.layout.error_parents == (0,)
    assert res_multi_err["b"].output.layout.error_parents == (0,)


def test_ragged_unresolved_dynamic_axis_paths() -> None:
    """Cover unresolved dynamic extra axis feeding ragged producer & consumer."""

    # Unresolved dynamic extra axis feeding producer & consumer (zero-work + error paths)
    @pipefunc(
        output_name="u_dyn",
        mapspec="chunks[i, j*] -> u_dyn[i, j*, k]",
        internal_shape=("?",),
    )
    def fail_dyn(chunks: int) -> list[int]:
        msg = f"fail {chunks}"
        raise ValueError(msg)

    @pipefunc(output_name="bad_prod", mapspec="u_dyn[i, :, k] -> bad_prod[i, k, m*]")
    def prod_unres(u_dyn: Any) -> list[int]:
        return [0]

    with pytest.raises(ValueError, match="Cannot resolve parent shape"):
        _map_dict(
            Pipeline([fail_dyn, prod_unres]),
            {"chunks": RaggedArray.from_lists([[1]])},
            error_handling="continue",
        )

    @pipefunc(output_name="u_out", mapspec="u_dyn[i, j*, k] -> u_out[i, j*, k]")
    def cons_unres(u_dyn: int) -> int:
        return u_dyn

    pipe_unres = Pipeline([fail_dyn, cons_unres])
    # Non-empty + no fixed_indices -> cannot resolve external shape
    with pytest.raises(ValueError, match="Cannot resolve external shape"):
        _map_dict(pipe_unres, {"chunks": RaggedArray.from_lists([[1]])}, error_handling="continue")

    # Empty ragged (total == 0) -> zero selected work with return_results=True and False
    empty_chunks = RaggedArray.from_lists([[], []])
    res_empty_true = _map_dict(pipe_unres, {"chunks": empty_chunks}, error_handling="continue")
    assert res_empty_true["u_out"].output.total == 0
    res_empty_false = _map_dict(
        pipe_unres,
        {"chunks": empty_chunks},
        error_handling="continue",
        return_results=False,
    )
    assert res_empty_false == {}

    # fixed_indices selecting an empty parent -> zero selected work
    res_empty_parent = _map_dict(
        pipe_unres,
        {"chunks": RaggedArray.from_lists([[], [1]])},
        fixed_indices={"i": 0},
        error_handling="continue",
    )
    assert res_empty_parent["u_out"].output.total == 1

    # Extra resolved axis m with empty slice vs non-empty fixed_indices
    @pipefunc(output_name="u_out_m", mapspec="u_dyn[i, j*, k], m[m] -> u_out_m[i, j*, k, m]")
    def cons_unres_m(u_dyn: int, m: int) -> int:
        return u_dyn + m

    pipe_unres_m = Pipeline([fail_dyn, cons_unres_m])
    res_empty_slice = _map_dict(
        pipe_unres_m,
        {"chunks": RaggedArray.from_lists([[1]]), "m": [10, 20]},
        fixed_indices={"m": slice(0, 0)},
        error_handling="continue",
    )
    assert res_empty_slice["u_out_m"].output.flat_data.shape[1] == 0
    with pytest.raises(ValueError, match="Cannot resolve external shape"):
        _map_dict(
            pipe_unres_m,
            {"chunks": RaggedArray.from_lists([[1]]), "m": [10, 20]},
            fixed_indices={"m": 0},
            error_handling="continue",
        )
