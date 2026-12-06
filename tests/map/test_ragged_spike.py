"""Spike gate tests (P1 and P2) for Option 3 ragged arrays."""

from __future__ import annotations

import importlib.util
import shutil
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

from pipefunc import NestedPipeFunc, Pipeline, pipefunc
from pipefunc.exceptions import ErrorSnapshot, PropagatedErrorSnapshot
from pipefunc.map import load_outputs
from pipefunc.map._ragged import RaggedArray

if TYPE_CHECKING:
    from pathlib import Path

has_zarr = importlib.util.find_spec("zarr") is not None

CORE_STORAGES = [
    "dict",
    "file_array",
    "shared_memory_dict",
    pytest.param(
        "zarr_file_array",
        marks=pytest.mark.skipif(not has_zarr, reason="zarr not installed"),
    ),
    pytest.param(
        "zarr_memory",
        marks=pytest.mark.skipif(not has_zarr, reason="zarr not installed"),
    ),
    pytest.param(
        "zarr_shared_memory",
        marks=pytest.mark.skipif(not has_zarr, reason="zarr not installed"),
    ),
]

EXTENDED_STORAGES = ["dict", "file_array"]


def _norm_val(v: Any) -> Any:
    if isinstance(v, (ErrorSnapshot, PropagatedErrorSnapshot)):
        return type(v).__name__
    if isinstance(v, (np.ndarray, np.generic)):
        return v.tolist()
    return v


def _ragged_list(ra: RaggedArray) -> list[Any]:
    assert isinstance(ra, RaggedArray), type(ra)

    def _convert(item: Any) -> Any:
        if isinstance(item, list):
            return [_convert(x) for x in item]
        return _norm_val(item)

    return _convert(ra.to_list())


# Top-level pipefuncs (picklable for ProcessPoolExecutor with spawn on macOS).


@pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
def _split(x: int) -> list[int]:
    if x < 0:
        msg = "bad parent"
        raise ValueError(msg)
    return [10 * x + k for k in range(x)]


@pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
def _embed(chunks: int) -> float:
    return chunks + 0.5


@pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
def _embed_bad(chunks: int) -> float:
    if chunks == 31:
        msg = "bad element"
        raise ValueError(msg)
    return chunks + 0.5


@pipefunc(output_name="s", mapspec="emb[i, :] -> s[i]")
def _total(emb: Any) -> float:
    return float(sum(emb))


@pipefunc(output_name="grand")
def _grand(s: Any, emb: Any) -> tuple[float, str]:
    return float(sum(s)), type(emb).__name__


@pipefunc(output_name="e", mapspec="chunks[i, j*], meta[i] -> e[i, j*]")
def _joined(chunks: int, meta: str) -> str:
    return f"{meta}{chunks}"


@pipefunc(output_name="x", mapspec="... -> x[i]", internal_shape="?")
def _dynamic_docs(n: int) -> list[int]:
    return list(range(n))


@pipefunc(output_name="tot")
def _whole_list(emb: Any) -> list[Any]:
    return emb.to_list()


# ---------------------------------------------------------------------------
# P1: Core scenarios across all storage backends
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("storage", CORE_STORAGES)
def test_p1_core_pipeline_and_load_outputs(storage: str, tmp_path: Path) -> None:
    pipeline = Pipeline([_split, _embed, _total, _grand])
    r = pipeline.map({"x": [2, 0, 3]}, run_folder=tmp_path, parallel=False, storage=storage)

    assert _ragged_list(r["chunks"].output) == [[20, 21], [], [30, 31, 32]]
    assert _ragged_list(r["emb"].output) == [[20.5, 21.5], [], [30.5, 31.5, 32.5]]
    assert list(r["s"].output) == [42.0, 0.0, 94.5]
    assert r["grand"].output == (136.5, "RaggedArray")

    chunks_lo, emb_lo, s_lo = load_outputs("chunks", "emb", "s", run_folder=tmp_path)
    assert _ragged_list(chunks_lo) == [[20, 21], [], [30, 31, 32]]
    assert _ragged_list(emb_lo) == [[20.5, 21.5], [], [30.5, 31.5, 32.5]]
    assert list(s_lo) == [42.0, 0.0, 94.5]


@pytest.mark.parametrize("storage", CORE_STORAGES)
def test_p1_mixed_and_multi_output(storage: str, tmp_path: Path) -> None:
    @pipefunc(output_name=("c", "n"), mapspec="x[i] -> c[i, j*], n[i]")
    def split_mixed(x):
        return [10 * x + k for k in range(x)], x

    r_mixed = Pipeline([split_mixed]).map(
        {"x": [2, 0, 3]},
        run_folder=tmp_path / "mixed",
        parallel=False,
        storage=storage,
    )
    assert _ragged_list(r_mixed["c"].output) == [[20, 21], [], [30, 31, 32]]
    assert list(r_mixed["n"].output) == [2, 0, 3]

    @pipefunc(output_name=("a", "b"), mapspec="x[i] -> a[i, j*], b[i, j*]")
    def split_two(x):
        return list(range(x)), np.arange(x) * 2.0

    @pipefunc(output_name="z", mapspec="a[i, j*], b[i, j*] -> z[i, j*]")
    def zipped(a, b):
        return a + b

    r_two = Pipeline([split_two, zipped]).map(
        {"x": [2, 0, 3]},
        run_folder=tmp_path / "two",
        parallel=False,
        storage=storage,
    )
    assert _ragged_list(r_two["a"].output) == [[0, 1], [], [0, 1, 2]]
    assert _ragged_list(r_two["b"].output) == [[0.0, 2.0], [], [0.0, 2.0, 4.0]]
    assert _ragged_list(r_two["z"].output) == [[0.0, 3.0], [], [0.0, 3.0, 6.0]]


def test_p1_producer_row_validation_errors() -> None:
    @pipefunc(output_name="c", mapspec="x[i] -> c[i, j*]")
    def returns_scalar(x):
        return x

    with pytest.raises(TypeError, match="list, tuple, or ndarray"):
        Pipeline([returns_scalar]).map({"x": [2]}, parallel=False, storage="dict")

    @pipefunc(output_name=("a", "b"), mapspec="x[i] -> a[i, j*], b[i, j*]")
    def unequal_rows(x):
        return list(range(x)), list(range(x + 1))

    with pytest.raises(ValueError, match="different lengths"):
        Pipeline([unequal_rows]).map({"x": [2]}, parallel=False, storage="dict")


@pytest.mark.parametrize("storage", CORE_STORAGES)
def test_p1_parent_join(storage: str, tmp_path: Path) -> None:
    r = Pipeline([_split, _joined]).map(
        {"x": [2, 0, 3], "meta": ["a", "b", "c"]},
        run_folder=tmp_path,
        parallel=False,
        storage=storage,
    )
    assert _ragged_list(r["e"].output) == [["a20", "a21"], [], ["c30", "c31", "c32"]]


def test_p1_parent_join_process_pool(tmp_path: Path) -> None:
    with ProcessPoolExecutor(2) as ex:
        r = Pipeline([_split, _joined]).map(
            {"x": [2, 0, 3], "meta": ["a", "b", "c"]},
            run_folder=tmp_path,
            executor=ex,
            storage="file_array",
        )
    assert _ragged_list(r["e"].output) == [["a20", "a21"], [], ["c30", "c31", "c32"]]


@pytest.mark.parametrize("storage", CORE_STORAGES)
def test_p1_root_ragged_input(storage: str, tmp_path: Path) -> None:
    @pipefunc(output_name="emb", mapspec="docs[i, j*] -> emb[i, j*]")
    def root_consumer(docs):
        return docs * 2

    r = Pipeline([root_consumer, _total]).map(
        {"docs": [[1, 2], [], [3, 4, 5]]},
        run_folder=tmp_path,
        parallel=False,
        storage=storage,
    )
    assert _ragged_list(r["emb"].output) == [[2, 4], [], [6, 8, 10]]
    assert list(r["s"].output) == [6.0, 0.0, 24.0]


def test_p1_root_input_variants_and_whole_consumer() -> None:
    @pipefunc(output_name="y", mapspec="docs[i, j*] -> y[i, j*]")
    def double(docs):
        return docs * 2

    @pipefunc(output_name="whole")
    def consume_whole(docs):
        return type(docs).__name__, docs.to_list()

    pipeline = Pipeline([double, consume_whole])
    ra_in = RaggedArray.from_rows([[1, 2], [], [3]])
    r_ra = pipeline.map({"docs": ra_in}, parallel=False, storage="dict")
    assert _ragged_list(r_ra["y"].output) == [[2, 4], [], [6]]
    assert r_ra["whole"].output == ("RaggedArray", [[1, 2], [], [3]])

    obj_arr = np.empty(3, dtype=object)
    obj_arr[0] = [1, 2]
    obj_arr[1] = []
    obj_arr[2] = [3]
    r_obj = pipeline.map({"docs": obj_arr}, parallel=False, storage="dict")
    assert _ragged_list(r_obj["y"].output) == [[2, 4], [], [6]]


@pytest.mark.parametrize("storage", CORE_STORAGES)
def test_p1_continue_failed_parent_and_element(storage: str, tmp_path: Path) -> None:
    called = {"grand": 0}

    @pipefunc(output_name="whole_emb")
    def whole_emb(emb):
        called["grand"] += 1
        return emb.to_list()

    pipeline = Pipeline([_split, _embed_bad, _total, whole_emb])
    r = pipeline.map(
        {"x": [2, -1, 3]},
        run_folder=tmp_path,
        parallel=False,
        storage=storage,
        error_handling="continue",
    )

    assert _ragged_list(r["chunks"].output) == [[20, 21], ["ErrorSnapshot"], [30, 31, 32]]
    assert r["chunks"].output.layout.offsets.tolist() == [0, 2, 3, 6]
    assert _ragged_list(r["emb"].output) == [
        [20.5, 21.5],
        ["PropagatedErrorSnapshot"],
        [30.5, "ErrorSnapshot", 32.5],
    ]
    assert [_norm_val(v) for v in r["s"].output] == [
        42.0,
        "PropagatedErrorSnapshot",
        "PropagatedErrorSnapshot",
    ]
    assert isinstance(r["whole_emb"].output, PropagatedErrorSnapshot)
    assert called["grand"] == 0


def test_p1_continue_process_pool_no_results_and_load(tmp_path: Path) -> None:
    with ProcessPoolExecutor(2) as ex:
        Pipeline([_split, _embed, _total]).map(
            {"x": [2, -1, 3]},
            run_folder=tmp_path,
            executor=ex,
            storage="file_array",
            error_handling="continue",
            return_results=False,
        )
    c, e, s = load_outputs("chunks", "emb", "s", run_folder=tmp_path)
    assert _ragged_list(c) == [[20, 21], ["ErrorSnapshot"], [30, 31, 32]]
    assert _ragged_list(e) == [[20.5, 21.5], ["PropagatedErrorSnapshot"], [30.5, 31.5, 32.5]]
    assert [_norm_val(v) for v in s.tolist()] == [42.0, "PropagatedErrorSnapshot", 94.5]


@pytest.mark.parametrize("storage", CORE_STORAGES)
def test_p1_full_resume(storage: str, tmp_path: Path) -> None:
    calls = {"split": 0, "embed": 0}

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def split_c(x):
        calls["split"] += 1
        return list(range(x))

    @pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
    def embed_c(chunks):
        calls["embed"] += 1
        return chunks * 2

    pipeline = Pipeline([split_c, embed_c, _total])
    pipeline.map({"x": [2, 0, 3]}, run_folder=tmp_path, parallel=False, storage=storage)
    assert calls == {"split": 3, "embed": 5}

    r = pipeline.map(
        {"x": [2, 0, 3]},
        run_folder=tmp_path,
        parallel=False,
        storage=storage,
        resume=True,
    )
    assert calls == {"split": 3, "embed": 5}
    assert _ragged_list(r["emb"].output) == [[0, 2], [], [0, 2, 4]]
    assert list(r["s"].output) == [2.0, 0.0, 6.0]


def test_p1_partial_resume_and_changed_layout_rejected(tmp_path: Path) -> None:
    calls = {"emb": 0}

    @pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
    def emb_c(chunks):
        calls["emb"] += 1
        return chunks + 1

    # Partial resume of consumer on file_array
    partial_dir = tmp_path / "partial"
    pipeline = Pipeline([_split, emb_c, _total])
    pipeline.map({"x": [2, 0, 3]}, run_folder=partial_dir, parallel=False, storage="file_array")
    assert calls["emb"] == 5

    files = sorted((partial_dir / "outputs" / "emb").glob("*"))
    victims = [f for f in files if f.name.startswith(("__3__", "__4__"))]
    assert len(victims) == 2
    for victim in victims:
        victim.unlink()

    r = pipeline.map(
        {"x": [2, 0, 3]},
        run_folder=partial_dir,
        parallel=False,
        storage="file_array",
        resume=True,
    )
    assert calls["emb"] == 7
    assert _ragged_list(r["emb"].output) == [[21, 22], [], [31, 32, 33]]

    # Resume with changed producer layout is rejected
    changed_dir = tmp_path / "changed"
    pipeline.map({"x": [2, 0, 3]}, run_folder=changed_dir, parallel=False, storage="file_array")
    shutil.rmtree(changed_dir / "outputs" / "chunks")
    with pytest.raises(ValueError, match="changed since the previous run"):
        pipeline.map(
            {"x": [1, 0, 3]},
            run_folder=changed_dir,
            parallel=False,
            storage="file_array",
            resume=True,
            resume_validation="skip",
        )


def test_p1_root_ragged_input_resume(tmp_path: Path) -> None:
    calls = {"n": 0}

    @pipefunc(output_name="emb", mapspec="docs[i, j*] -> emb[i, j*]")
    def rc(docs):
        calls["n"] += 1
        return docs * 2

    pipeline = Pipeline([rc, _total])
    docs = [[1, 2], [], [3, 4, 5]]
    pipeline.map({"docs": docs}, run_folder=tmp_path, parallel=False, storage="file_array")
    assert calls["n"] == 5

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = pipeline.map(
            {"docs": docs},
            run_folder=tmp_path,
            parallel=False,
            storage="file_array",
            resume=True,
        )
    assert calls["n"] == 5
    assert _ragged_list(r["emb"].output) == [[2, 4], [], [6, 8, 10]]

    with pytest.raises(ValueError, match="do not match previous run"):
        pipeline.map(
            {"docs": [[1, 2, 9], [], [3, 4, 5]]},
            run_folder=tmp_path,
            parallel=False,
            storage="file_array",
            resume=True,
        )


@pytest.mark.parametrize("storage", CORE_STORAGES)
def test_p1_process_pool_with_chunksizes(storage: str, tmp_path: Path) -> None:
    pipeline = Pipeline([_split, _embed, _total, _grand])
    with ProcessPoolExecutor(2) as ex:
        r = pipeline.map(
            {"x": [2, 0, 3]},
            run_folder=tmp_path,
            executor=ex,
            storage=storage,
            chunksizes=2,
        )
    assert _ragged_list(r["emb"].output) == [[20.5, 21.5], [], [30.5, 31.5, 32.5]]
    assert list(r["s"].output) == [42.0, 0.0, 94.5]
    assert r["grand"].output == (136.5, "RaggedArray")


@pytest.mark.parametrize("storage", CORE_STORAGES)
def test_p1_eager_scheduling(storage: str, tmp_path: Path) -> None:
    pipeline = Pipeline([_split, _embed, _total, _grand])
    r = pipeline.map(
        {"x": [2, 0, 3]},
        run_folder=tmp_path / "serial",
        parallel=False,
        storage=storage,
        scheduling_strategy="eager",
    )
    assert _ragged_list(r["emb"].output) == [[20.5, 21.5], [], [30.5, 31.5, 32.5]]
    assert r["grand"].output == (136.5, "RaggedArray")

    if storage == "file_array":
        with ProcessPoolExecutor(2) as ex:
            r_pool = pipeline.map(
                {"x": [2, 0, 3]},
                run_folder=tmp_path / "pool",
                executor=ex,
                storage=storage,
                scheduling_strategy="eager",
            )
        assert _ragged_list(r_pool["emb"].output) == [[20.5, 21.5], [], [30.5, 31.5, 32.5]]


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", CORE_STORAGES)
@pytest.mark.parametrize("strategy", ["generation", "eager"])
async def test_p1_map_async(
    storage: str,
    strategy: Literal["generation", "eager"],
    tmp_path: Path,
) -> None:
    pipeline = Pipeline([_split, _embed, _total])
    with ThreadPoolExecutor(2) as ex:
        r = await pipeline.map_async(
            {"x": [2, 0, 3]},
            run_folder=tmp_path,
            executor=ex,
            storage=storage,
            scheduling_strategy=strategy,
        ).task
    assert _ragged_list(r["emb"].output) == [[20.5, 21.5], [], [30.5, 31.5, 32.5]]
    assert list(r["s"].output) == [42.0, 0.0, 94.5]


@pytest.mark.parametrize("storage", CORE_STORAGES)
def test_p1_return_results_false_and_load_outputs(storage: str, tmp_path: Path) -> None:
    pipeline = Pipeline([_split, _embed, _total])
    r = pipeline.map(
        {"x": [2, 0, 3]},
        run_folder=tmp_path,
        parallel=False,
        storage=storage,
        return_results=False,
    )
    assert r == {}
    emb, s = load_outputs("emb", "s", run_folder=tmp_path)
    assert _ragged_list(emb) == [[20.5, 21.5], [], [30.5, 31.5, 32.5]]
    assert list(s) == [42.0, 0.0, 94.5]


@pytest.mark.parametrize("storage", CORE_STORAGES)
def test_p1_cache_true(storage: str, tmp_path: Path) -> None:
    calls = {"n": 0}

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]", cache=True)
    def split_ones(x):
        return [1] * x

    @pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]", cache=True)
    def embed_cached(chunks):
        calls["n"] += 1
        return chunks * 2

    pipeline = Pipeline([split_ones, embed_cached], cache_type="lru")
    r = pipeline.map({"x": [2, 0, 3]}, run_folder=tmp_path, parallel=False, storage=storage)
    assert calls["n"] == 1
    assert _ragged_list(r["emb"].output) == [[2, 2], [], [2, 2, 2]]


def test_p1_extras_progress_introspection_nested_and_zip(tmp_path: Path) -> None:
    # Headless progress + introspection
    pipeline = Pipeline([_split, _embed, _total])
    r = pipeline.map(
        {"x": [2, 0, 3]},
        run_folder=tmp_path / "prog",
        parallel=False,
        show_progress="headless",
    )
    assert _ragged_list(r["emb"].output) == [[20.5, 21.5], [], [30.5, 31.5, 32.5]]
    assert pipeline.mapspec_axes["chunks"] == ("i", "j*")
    assert pipeline.mapspec_dimensions["chunks"] == 2

    # Numeric 1-D and 2-D ndarray rows preserve typed values
    @pipefunc(output_name="c1", mapspec="x[i] -> c1[i, j*]")
    def sp_1d(x):
        return np.arange(x, dtype=float)

    @pipefunc(output_name="e1", mapspec="c1[i, j*] -> e1[i, j*]")
    def e_1d(c1):
        return c1 + 1.0

    r1 = Pipeline([sp_1d, e_1d]).map({"x": [2, 0, 3]}, parallel=False, storage="dict")
    assert r1["c1"].output.values.dtype == np.float64
    assert r1["c1"].output.values.tolist() == [0.0, 1.0, 0.0, 1.0, 2.0]

    @pipefunc(output_name="c2", mapspec="x[i] -> c2[i, j*]")
    def sp_2d(x):
        return np.ones((x, 2))

    @pipefunc(output_name="e2", mapspec="c2[i, j*] -> e2[i, j*]")
    def e_2d(c2):
        return c2.shape

    r2 = Pipeline([sp_2d, e_2d]).map({"x": [2, 0, 3]}, parallel=False, storage="dict")
    assert r2["c2"].output.values.shape == (5, 2)
    assert r2["e2"].output.to_list() == [[(2,), (2,)], [], [(2,), (2,), (2,)]]

    # NestedPipeFunc of two consumers
    @pipefunc(output_name="a", mapspec="chunks[i, j*] -> a[i, j*]")
    def fa(chunks):
        return chunks + 1

    @pipefunc(output_name="b", mapspec="a[i, j*] -> b[i, j*]")
    def fb(a):
        return a * 2

    nested = NestedPipeFunc([fa, fb])
    rn = Pipeline([_split, nested]).map({"x": [2, 0, 3]}, parallel=False, storage="dict")
    assert _ragged_list(rn["b"].output) == [[42, 44], [], [62, 64, 66]]

    # Zip across two producers: matching lengths pass, mismatched raise ValueError
    @pipefunc(output_name="other", mapspec="x[i] -> other[i, j*]")
    def split_same(x):
        return ["a"] * x

    @pipefunc(output_name="other", mapspec="x[i] -> other[i, j*]")
    def split_diff(x):
        return ["a"] * (x + 1)

    @pipefunc(output_name="z", mapspec="chunks[i, j*], other[i, j*] -> z[i, j*]")
    def zip_two(chunks, other):
        return f"{chunks}{other}"

    rz = Pipeline([_split, split_same, zip_two]).map(
        {"x": [2, 0, 1]},
        parallel=False,
        storage="dict",
    )
    assert _ragged_list(rz["z"].output) == [["20a", "21a"], [], ["10a"]]

    with pytest.raises(ValueError, match="do not share the same layout"):
        Pipeline([_split, split_diff, zip_two]).map(
            {"x": [2, 0, 1]},
            parallel=False,
            storage="dict",
        )


def test_p1_two_independent_ragged_groups() -> None:
    @pipefunc(output_name="c2", mapspec="z[m] -> c2[m, n*]")
    def split2(z):
        return ["a"] * z

    @pipefunc(output_name="e2", mapspec="c2[m, n*] -> e2[m, n*]")
    def e2(c2):
        return c2 + "!"

    r = Pipeline([_split, split2, _embed, e2]).map(
        {"x": [2, 0], "z": [1, 2]},
        parallel=False,
        storage="dict",
    )
    assert _ragged_list(r["emb"].output) == [[20.5, 21.5], []]
    assert _ragged_list(r["e2"].output) == [["a!"], ["a!", "a!"]]


# ---------------------------------------------------------------------------
# P2: Extended scenarios on dict and file_array (+ G1, G2, G3, T1, T2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("storage", EXTENDED_STORAGES)
def test_p2_trailing_broadcast_and_reductions(storage: str, tmp_path: Path) -> None:
    @pipefunc(output_name="o", mapspec="chunks[i, j*], scale[k] -> o[i, j*, k]")
    def scaled(chunks, scale):
        return chunks * scale

    @pipefunc(output_name="r", mapspec="o[i, :, k] -> r[i, k]")
    def red_k(o):
        return int(sum(o))

    @pipefunc(output_name="r2", mapspec="o[i, :, :] -> r2[i]")
    def red_all(o):
        return np.shape(o)

    @pipefunc(output_name="q", mapspec="o[i, j*, :] -> q[i, j*]")
    def red_trailing(o):
        return int(sum(o))

    @pipefunc(output_name="sq", mapspec="q[i, :] -> sq[i]")
    def sum_q(q):
        return int(sum(q))

    r = Pipeline([_split, scaled, red_k, red_all, red_trailing, sum_q]).map(
        {"x": [2, 0, 3], "scale": [1, 10]},
        run_folder=tmp_path / "bcast",
        parallel=False,
        storage=storage,
    )
    o = r["o"].output
    assert o.values.shape == (5, 2)
    assert o[0].tolist() == [[20, 200], [21, 210]]
    assert r["r"].output.tolist() == [[41, 410], [0, 0], [93, 930]]
    assert list(r["r2"].output) == [(2, 2), (0, 2), (3, 2)]
    assert _ragged_list(r["q"].output) == [[220, 231], [], [330, 341, 352]]
    assert r["sq"].output.tolist() == [451, 0, 1023]

    # Mixed parent + trailing input w[i, m] and reduced parent-joined regular input w[i, :]
    @pipefunc(output_name="b", mapspec="chunks[i, j*], w[i, m] -> b[i, j*, m]")
    def mixed_w(chunks, w):
        return chunks * w

    @pipefunc(output_name="c", mapspec="chunks[i, j*], w[i, :] -> c[i, j*]")
    def reduced_w(chunks, w):
        return chunks * int(sum(w))

    r_w = Pipeline([_split, mixed_w, reduced_w]).map(
        {"x": [2, 0, 1], "w": np.array([[1, 10], [2, 20], [3, 30]])},
        run_folder=tmp_path / "mixed_w",
        parallel=False,
        storage=storage,
    )
    assert _ragged_list(r_w["b"].output) == [[[20, 200], [21, 210]], [], [[30, 300]]]
    assert _ragged_list(r_w["c"].output) == [[220, 231], [], [330]]


@pytest.mark.parametrize("storage", EXTENDED_STORAGES)
def test_p2_multi_parent_and_subset_join(storage: str, tmp_path: Path) -> None:
    @pipefunc(output_name="mp", mapspec="x[i], y[k] -> mp[i, k, j*]")
    def multi(x, y):
        return [f"{x}{y}{t}" for t in range(x + y)]

    @pipefunc(output_name="mp2", mapspec="mp[i, k, j*] -> mp2[i, k, j*]")
    def multi2(mp):
        return mp.upper() + "!"

    @pipefunc(output_name="mr", mapspec="mp2[i, k, :] -> mr[i, k]")
    def multi_red(mp2):
        return len(mp2)

    @pipefunc(output_name="joined_k", mapspec="mp[i, k, j*], meta[k] -> joined_k[i, k, j*]")
    def sub_join(mp, meta):
        return f"{mp}-{meta}"

    r = Pipeline([multi, multi2, multi_red, sub_join]).map(
        {"x": [0, 1], "y": [1, 2, 0], "meta": ["A", "B", "C"]},
        run_folder=tmp_path,
        parallel=False,
        storage=storage,
    )
    m = r["mp2"].output
    assert m.layout.parent_shape == (2, 3)
    assert m.layout.offsets.tolist() == [0, 1, 3, 3, 5, 8, 9]
    assert r["mr"].output.tolist() == [[1, 2, 0], [2, 3, 1]]
    assert m[1, 2].tolist() == ["100!"]
    assert _ragged_list(r["joined_k"].output) == [
        [["010-A"], ["020-B", "021-B"], []],
        [["110-A", "111-A"], ["120-B", "121-B", "122-B"], ["100-C"]],
    ]


@pytest.mark.parametrize("storage", EXTENDED_STORAGES)
def test_p2_rechunk(storage: str, tmp_path: Path) -> None:
    @pipefunc(output_name="t", mapspec="emb[i, :] -> t[i, n*]")
    def rechunk(emb):
        return [int(v) for v in emb for _ in range(2)]

    @pipefunc(output_name="u", mapspec="t[i, n*] -> u[i, n*]")
    def neg(t):
        return -t

    r = Pipeline([_split, _embed, rechunk, neg]).map(
        {"x": [2, 0, 1]},
        run_folder=tmp_path,
        parallel=False,
        storage=storage,
    )
    assert _ragged_list(r["t"].output) == [[20, 20, 21, 21], [], [10, 10]]
    assert _ragged_list(r["u"].output) == [[-20, -20, -21, -21], [], [-10, -10]]


@pytest.mark.parametrize(
    ("storage", "parallel", "strategy"),
    [
        ("dict", False, "generation"),
        ("dict", False, "eager"),
        ("file_array", False, "generation"),
        ("file_array", True, "generation"),
        pytest.param(
            "zarr_file_array",
            False,
            "generation",
            marks=pytest.mark.skipif(not has_zarr, reason="zarr not installed"),
        ),
    ],
)
def test_p2_dynamic_parent_axis_upstream(
    storage: str,
    parallel: bool,
    strategy: Literal["generation", "eager"],
    tmp_path: Path,
) -> None:
    pipeline = Pipeline([_dynamic_docs, _split, _embed, _total, _whole_list])
    r = pipeline.map(
        {"n": 4},
        run_folder=tmp_path,
        parallel=parallel,
        storage=storage,
        scheduling_strategy=strategy,
    )
    expected_emb = [[], [10.5], [20.5, 21.5], [30.5, 31.5, 32.5]]
    assert _ragged_list(r["emb"].output) == expected_emb
    assert r["s"].output.tolist() == [0.0, 10.5, 42.0, 94.5]
    assert r["tot"].output == expected_emb


def test_p2_dynamic_parent_axis_resume(tmp_path: Path) -> None:
    pipeline = Pipeline([_dynamic_docs, _split, _embed, _total])
    pipeline.map({"n": 4}, run_folder=tmp_path, parallel=False, storage="file_array")
    r = pipeline.map(
        {"n": 4},
        run_folder=tmp_path,
        parallel=False,
        storage="file_array",
        resume=True,
    )
    assert r["s"].output.tolist() == [0.0, 10.5, 42.0, 94.5]


@pytest.mark.parametrize("storage", EXTENDED_STORAGES)
def test_p2_slurm_style_routing_continue_t1(
    storage: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "pipefunc.map._run.should_filter_error_indices",
        lambda _ex, eh: eh == "continue",
    )

    @pipefunc(output_name="x2", mapspec="x[i] -> x2[i]")
    def prep(x):
        if x < 0:
            msg = "bad"
            raise ValueError(msg)
        return x

    @pipefunc(output_name="chunks", mapspec="x2[i] -> chunks[i, j*]")
    def split_p(x2):
        return [10 * x2 + k for k in range(x2)]

    with ThreadPoolExecutor(2) as ex:
        r = Pipeline([prep, split_p, _embed]).map(
            {"x": [2, -1, 3]},
            run_folder=tmp_path,
            executor=ex,
            error_handling="continue",
            storage=storage,
        )

    assert _ragged_list(r["chunks"].output) == [
        [20, 21],
        ["PropagatedErrorSnapshot"],
        [30, 31, 32],
    ]
    assert _ragged_list(r["emb"].output) == [
        [20.5, 21.5],
        ["PropagatedErrorSnapshot"],
        [30.5, 31.5, 32.5],
    ]


@pytest.mark.asyncio
async def test_p2_slurm_style_routing_continue_async_t1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "pipefunc.map._run.should_filter_error_indices",
        lambda _ex, eh: eh == "continue",
    )

    @pipefunc(output_name="x2", mapspec="x[i] -> x2[i]")
    def prep(x):
        if x < 0:
            msg = "bad"
            raise ValueError(msg)
        return x

    @pipefunc(output_name="chunks", mapspec="x2[i] -> chunks[i, j*]")
    def split_p(x2):
        return [10 * x2 + k for k in range(x2)]

    with ThreadPoolExecutor(2) as ex:
        r = (
            await Pipeline([prep, split_p, _embed])
            .map_async(
                {"x": [2, -1, 3]},
                run_folder=tmp_path,
                executor=ex,
                error_handling="continue",
                storage="dict",
            )
            .task
        )

    assert _ragged_list(r["emb"].output) == [
        [20.5, 21.5],
        ["PropagatedErrorSnapshot"],
        [30.5, 31.5, 32.5],
    ]


@pytest.mark.parametrize("storage", EXTENDED_STORAGES)
@pytest.mark.parametrize("strategy", ["generation", "eager"])
def test_p2_all_empty_and_zero_parents_t2(
    storage: str,
    strategy: Literal["generation", "eager"],
    tmp_path: Path,
) -> None:
    pipeline = Pipeline([_split, _embed, _total, _whole_list])

    r_empty = pipeline.map(
        {"x": [0, 0]},
        run_folder=tmp_path / "empty_rows",
        parallel=False,
        storage=storage,
        scheduling_strategy=strategy,
    )
    assert sorted(r_empty) == ["chunks", "emb", "s", "tot"]
    assert _ragged_list(r_empty["emb"].output) == [[], []]
    assert r_empty["s"].output.tolist() == [0.0, 0.0]
    assert r_empty["tot"].output == [[], []]

    r_zero = pipeline.map(
        {"x": []},
        run_folder=tmp_path / "zero_parents",
        parallel=False,
        storage=storage,
        scheduling_strategy=strategy,
    )
    assert sorted(r_zero) == ["chunks", "emb", "s", "tot"]
    assert len(r_zero["emb"].output) == 0
    assert r_zero["s"].output.tolist() == []
    assert r_zero["tot"].output == []


@pytest.mark.parametrize("storage", EXTENDED_STORAGES)
def test_p2_g1_two_parent_nested_root_input(storage: str, tmp_path: Path) -> None:
    @pipefunc(output_name="y", mapspec="docs[i, k, j*] -> y[i, k, j*]")
    def double(docs):
        return docs * 2

    pipeline = Pipeline([double])
    nested = [[[1, 2], []], [[3], [4, 5, 6]]]
    r = pipeline.map({"docs": nested}, run_folder=tmp_path, parallel=False, storage=storage)
    y = r["y"].output
    assert isinstance(y, RaggedArray)
    assert y.layout.parent_shape == (2, 2)
    assert y.layout.offsets.tolist() == [0, 2, 2, 3, 6]
    assert np.asarray(y.values).tolist() == [2, 4, 6, 8, 10, 12]
    assert _ragged_list(y) == [[[2, 4], []], [[6], [8, 10, 12]]]
    assert y[1, 1].tolist() == [8, 10, 12]
    assert y[-1, -1].tolist() == [8, 10, 12]

    # Resume works on two-parent root input
    r2 = pipeline.map(
        {"docs": nested},
        run_folder=tmp_path,
        parallel=False,
        storage=storage,
        resume=True,
    )
    assert r2["y"].output == y


def test_p2_g1_from_nested_unit_cases() -> None:
    ra = RaggedArray.from_nested([[[1, 2], []], [[3], [4, 5, 6]]], parent_ndim=2)
    assert ra.parent_shape == (2, 2)
    assert ra.lengths.tolist() == [[2, 0], [1, 3]]
    assert ra.to_list() == [[[1, 2], []], [[3], [4, 5, 6]]]

    # Passing an existing RaggedArray validates parent_ndim
    assert RaggedArray.from_nested(ra, parent_ndim=2) is ra
    with pytest.raises(ValueError, match="parent axis"):
        RaggedArray.from_nested(ra, parent_ndim=1)

    # Non-rectangular parent axes raise ValueError
    with pytest.raises(ValueError, match="rectangular"):
        RaggedArray.from_nested([[[1]], [[2], [3]]], parent_ndim=2)

    # Empty 2-parent nested lists preserve parent_ndim
    ra_empty = RaggedArray.from_nested([[], []], parent_ndim=2)
    assert ra_empty.parent_shape == (2, 0)
    assert ra_empty.to_list() == [[], []]


@pytest.mark.parametrize("storage", EXTENDED_STORAGES)
def test_p2_g2_continue_skips_whole_array_consumer(storage: str, tmp_path: Path) -> None:
    calls = {"whole_chunks": 0, "whole_emb": 0}

    @pipefunc(output_name="wc")
    def whole_chunks(chunks):
        calls["whole_chunks"] += 1
        return chunks.to_list()

    @pipefunc(output_name="we")
    def whole_emb(emb):
        calls["whole_emb"] += 1
        return emb.to_list()

    r = Pipeline([_split, _embed, whole_chunks, whole_emb]).map(
        {"x": [2, -1, 3]},
        run_folder=tmp_path,
        parallel=False,
        storage=storage,
        error_handling="continue",
    )
    assert calls == {"whole_chunks": 0, "whole_emb": 0}
    assert isinstance(r["wc"].output, PropagatedErrorSnapshot)
    assert r["wc"].output.reason == "array_contains_errors"
    assert isinstance(r["we"].output, PropagatedErrorSnapshot)
    assert r["we"].output.reason == "array_contains_errors"


def test_p2_g3_reject_consumer_with_reduced_ragged_second_input() -> None:
    @pipefunc(output_name="emb2", mapspec="x[i] -> emb2[i, q*]")
    def emb2(x):
        return [0] * (x + 1)

    @pipefunc(output_name="d", mapspec="chunks[i, j*], emb2[i, :] -> d[i, j*]")
    def dd(chunks, emb2):
        return chunks + len(emb2)

    with pytest.raises(NotImplementedError, match="cannot also reduce ragged input"):
        Pipeline([_split, emb2, dd])
