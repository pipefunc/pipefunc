"""Tests for error handling, staging, dynamic shapes, and resume validation with ragged arrays."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

from pipefunc import Pipeline, RaggedArray, pipefunc
from pipefunc._run_status import status_from_run_folder
from pipefunc._utils import dump as pf_dump
from pipefunc.exceptions import ErrorSnapshot, PropagatedErrorSnapshot
from pipefunc.map import RunInfo, load_all_outputs, load_outputs
from pipefunc.map._ragged_io import (
    load_ragged_offsets,
    ragged_staging_dir,
    read_ragged_storage_flat,
    read_unresolved_ragged_slice,
    save_ragged_offsets,
    stage_producer_parent,
)
from pipefunc.map._run_info import _persisted_output_has_data, _update_shape_in_store
from pipefunc.map._storage_array._dict import DictArray, SharedMemoryDictArray

if TYPE_CHECKING:
    from pathlib import Path

has_zarr = importlib.util.find_spec("zarr") is not None
_DISK_STORAGES = ["file_array", *(["zarr_file_array"] if has_zarr else [])]
_PERSIST_STORAGES = ["file_array", "dict", *(["zarr_file_array"] if has_zarr else [])]
_ra = RaggedArray.from_lists
_CHUNKS_1_23 = [[1], [2, 3]]
_CHUNKS_10_20 = [[10], [20]]


# ---------------------------------------------------------------------------
# Module-level picklable functions (for ProcessPoolExecutor tests)
# ---------------------------------------------------------------------------


@pipefunc(output_name="out", mapspec="chunks[i, j*], k[k] -> out[i, j*, k, p]", internal_shape="?")
def _fail_at_k0_dynamic(chunks: int, k: int) -> np.ndarray:
    if k == 0:
        msg = f"fail at k=0 for {chunks}"
        raise ValueError(msg)
    return np.array([chunks, chunks + 1])


@pipefunc(output_name="summary", mapspec="out[i, :, k, :] -> summary[i, k]")
def _sum_dynamic_out(out: np.ndarray) -> int:
    return int(np.sum(out))


@pipefunc(output_name=("chunks", "count"), mapspec="x[i] -> chunks[i, j*], count[i]")
def _mixed_producer_with_drift(x: int, mode_file: str) -> tuple[list[int], int]:
    from pathlib import Path

    mode = Path(mode_file).read_text(encoding="utf-8").strip()
    if mode == "drift":
        return [x * 100] * (x + 2), 900 + x
    return [x * 10 + j for j in range(x)], 100 * x + x


@pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
def _split_doc(doc: str) -> list[str]:
    return doc.split()


@pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
def _embed_chunk(chunks: str) -> int:
    return len(chunks)


@pipefunc(output_name="summary", mapspec="emb[i, :] -> summary[i]")
def _sum_emb(emb: np.ndarray) -> int:
    return int(np.sum(emb))


@pipefunc(output_name="w", mapspec="v[i, j*, :] -> w[i, j*]")
def _sum_v_elem(v: np.ndarray) -> int:
    return int(np.sum(v))


@pipefunc(output_name="width", mapspec="v[i, :, :] -> width[i]")
def _v_width(v: np.ndarray) -> int:
    return int(v.shape[-1])


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _map_kw(storage: str = "file_array", **extra: Any) -> dict[str, Any]:
    return {"storage": storage, "persist_memory": storage == "dict", "parallel": False, **extra}


def _map(
    pipeline: Pipeline,
    inputs: dict[str, Any],
    run_folder: Path | None = None,
    *,
    storage: Any = "file_array",
    **extra: Any,
) -> Any:
    persist_memory = extra.pop("persist_memory", storage == "dict")
    return pipeline.map(
        inputs,
        run_folder=run_folder,
        storage=storage,
        persist_memory=persist_memory,
        parallel=False,
        **extra,
    )


def _snapshot_disk_tree(root: Path) -> tuple[list[str], dict[str, bytes], dict[str, int]]:
    """Snapshot directory tree, file bytes, and `outputs/` mtimes."""
    dirs = [str(p.relative_to(root)) for p in sorted(root.rglob("*")) if p.is_dir()]
    files = {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }
    out_dir = root / "outputs"
    mtimes = (
        {
            str(p.relative_to(root)): p.stat().st_mtime_ns
            for p in sorted(out_dir.rglob("*"))
            if p.is_file()
        }
        if out_dir.exists()
        else {}
    )
    return dirs, files, mtimes


def _assert_resume_rejected_unchanged(
    pipeline: Pipeline,
    inputs: dict[str, Any],
    run_folder: Path,
    match: str,
    *,
    resume_validations: tuple[Literal["auto", "strict", "skip"], ...] = ("auto", "skip"),
    **map_kwargs: Any,
) -> None:
    before = _snapshot_disk_tree(run_folder)
    for rv in resume_validations:
        with pytest.raises(ValueError, match=match):
            pipeline.map(
                inputs,
                run_folder=run_folder,
                resume=True,
                resume_validation=rv,
                **map_kwargs,
            )
        assert _snapshot_disk_tree(run_folder) == before


def _assert_subpipeline_resume_rejected(
    pipeline: Pipeline,
    inputs: dict[str, Any],
    run_folder: Path,
    outputs: list[str],
    match: str,
    **map_kwargs: Any,
) -> None:
    _assert_resume_rejected_unchanged(
        pipeline,
        inputs,
        run_folder,
        match,
        output_names=outputs,
        **map_kwargs,
    )
    sub = pipeline.subpipeline(output_names=set(outputs))
    _assert_resume_rejected_unchanged(sub, inputs, run_folder, match, **map_kwargs)


def _assert_unresolved_out_on_disk(
    run_folder: Path,
    expected_resolved: tuple[Any, ...],
    expected_shape: tuple[int | None, ...],
    *,
    check_status: bool = False,
    expect_pending: bool = False,
) -> RaggedArray:
    assert RunInfo.load(run_folder).resolved_shapes["out"] == expected_resolved
    assert not (run_folder / "_ragged_pending_errors").exists()
    if check_status:
        st = status_from_run_folder(run_folder)
        assert st["outputs"]["out"]["progress"] == 0.0
        assert st["outputs"]["out"]["complete"] is False
        if expect_pending:
            assert st["status"] == "pending"
    loaded = load_outputs("out", run_folder=run_folder)
    _assert_empty_masked_ra(loaded, expected_shape)
    return loaded


def _assert_empty_masked_ra(arr: Any, expected_shape: tuple[int | None, ...]) -> None:
    assert isinstance(arr, RaggedArray)
    assert (arr.shape, isinstance(arr.flat_data, np.ma.MaskedArray), arr.flat_data.size) == (
        expected_shape,
        True,
        0,
    )


def _assert_out_shape_on_disk(
    run_folder: Path,
    res: Any,
    expected_resolved: tuple[Any, ...],
    expected_shape: tuple[int | None, ...],
) -> tuple[RaggedArray, dict[str, Any]]:
    assert res["out"].output.shape == expected_shape
    assert RunInfo.load(run_folder).resolved_shapes["out"] == expected_resolved
    loaded_out = load_outputs("out", run_folder=run_folder)
    assert isinstance(loaded_out, RaggedArray)
    assert loaded_out.shape == expected_shape
    loaded_all = load_all_outputs(run_folder)
    assert loaded_all["out"].shape == expected_shape
    return loaded_out, loaded_all


def _assert_downstream_all_error_rejects(
    pipe_down: Pipeline,
    inputs: dict[str, Any],
    down_dir: Path,
    **kw: Any,
) -> None:
    res_d1 = pipe_down.map(inputs, run_folder=down_dir, fixed_indices={"k": 0}, **kw)
    if kw.get("return_results", True):
        summary_d1 = res_d1["summary"].output
    else:
        assert res_d1 == {}
        out_d1, summary_d1 = load_outputs("out", "summary", run_folder=down_dir)
        assert out_d1.shape == (2, None, 2, 0)
    assert all(isinstance(summary_d1[i, 0], PropagatedErrorSnapshot) for i in range(2))
    assert RunInfo.load(down_dir).resolved_shapes["out"] == (3, 2, "?")
    with pytest.raises(ValueError, match="unresolved dynamic shape"):
        pipe_down.map(inputs, run_folder=down_dir, resume=True, fixed_indices={"k": 1}, **kw)


def _make_chunks_doubled_pipeline(
    calls: dict[str, int] | None = None,
    mode: dict[str, int] | None = None,
) -> Pipeline:
    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def make_chunks(x: int) -> list[int]:
        if calls is not None:
            calls["chunks"] += 1
        n = x if (mode is None or mode["run"] == 1) else (3 - x)
        return [x] * n

    @pipefunc(output_name="doubled", mapspec="chunks[i, j*] -> doubled[i, j*]")
    def double(chunks: int) -> int:
        if calls is not None:
            calls["doubled"] += 1
        return 2 * chunks

    return Pipeline([make_chunks, double])


def _make_dynamic_expand_pipeline(
    *,
    with_reducer: bool = False,
    list_width3: bool = False,
) -> Pipeline:
    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def make_chunks(x: int) -> list[int]:
        return list(range(x)) if list_width3 else [x] * x

    @pipefunc(
        output_name="out",
        mapspec="chunks[i, j*], v[k] -> out[k, i, j*, p]",
        internal_shape=("?",) if list_width3 else "?",
    )
    def expand(chunks: int, v: int) -> Any:
        if list_width3:
            return [chunks + v, chunks + v + 1, chunks + v + 2]
        return np.array([chunks + v, chunks - v])

    funcs: list[Any] = [make_chunks, expand]
    if with_reducer:

        @pipefunc(output_name="summary", mapspec="out[:, i, :, :] -> summary[i]")
        def summarize(out: np.ndarray) -> tuple[int, ...]:
            return out.shape

        funcs.append(summarize)
    return Pipeline(funcs)


def _make_k_failing_dynamic(
    calls: list[Any] | None = None,
    *,
    fail_below: int = 1,
    width: int = 2,
    second_offset: int = 1,
    record_k_only: bool = False,
) -> Any:
    @pipefunc(
        output_name="out",
        mapspec="chunks[i, j*], k[k] -> out[i, j*, k, p]",
        internal_shape="?",
    )
    def compute(chunks: int, k: int) -> np.ndarray:
        if calls is not None:
            calls.append(k if record_k_only else (chunks, k))
        if k < fail_below:
            msg = f"fail at k={k} for {chunks}"
            raise ValueError(msg)
        if width == 3:
            return np.array([chunks, chunks + 1, chunks + 2])
        return np.array([chunks, chunks + second_offset])

    return compute


def _make_dynamic_v(
    failing: dict[str, bool] | None = None,
    *,
    always_fail: bool = False,
    second_elem: str = "double",
) -> Any:
    @pipefunc(output_name="v", mapspec="chunks[i, j*] -> v[i, j*, p]", internal_shape="?")
    def produce_v(chunks: int) -> np.ndarray:
        if always_fail or (failing is not None and failing["flag"]):
            msg = f"fail v for {chunks}"
            raise RuntimeError(msg)
        val2 = chunks * 2 if second_elem == "double" else chunks + 1
        return np.array([chunks, val2])

    return produce_v


def _make_vb_func(failing: dict[str, bool] | None = None) -> Any:
    @pipefunc(output_name=("v", "b"), mapspec="chunks[i, j*] -> v[i, j*, p], b[i, j*, p]")
    def make_vb(chunks: int) -> tuple[np.ndarray, np.ndarray]:
        if failing is not None and failing["flag"]:
            msg = f"fail {chunks}"
            raise RuntimeError(msg)
        return np.array([chunks, 2 * chunks]), np.array([chunks + 1, chunks + 2])

    return make_vb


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
    assert (actual.shape, actual.dtype) == (expected.shape, expected.dtype)
    if masked:
        assert np.array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
        valid = ~np.ma.getmaskarray(expected)
        assert np.asarray(actual.data)[valid].tolist() == np.asarray(expected.data)[valid].tolist()
    else:
        assert actual.tolist() == expected.tolist()


# ===========================================================================
# 1. Error Handling ("raise" and "continue")
# ===========================================================================


def test_error_handling_continue_propagates_error_parent_vs_valid_empty_row() -> None:
    reducer_seen: list[list[Any]] = []

    @pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
    def split(doc: str) -> list[str]:
        if doc == "FAIL":
            msg = "bad doc"
            raise ValueError(msg)
        return doc.split()

    @pipefunc(output_name="summary", mapspec="emb[i, :] -> summary[i]")
    def summarize(emb: np.ndarray) -> int:
        reducer_seen.append(emb.tolist())
        return int(np.sum(emb))

    @pipefunc(output_name="whole_count")
    def whole_count(emb: RaggedArray) -> int:
        return emb.total

    pipeline = Pipeline([split, _embed_chunk, summarize, whole_count])
    inputs = {"doc": ["ok hi", "", "FAIL", "yes"]}

    with pytest.raises(ValueError, match="bad doc"):
        _map(pipeline, inputs, storage="dict", error_handling="raise")

    # error_handling="continue" isolates failed parent into 1-slot error entry,
    # while valid empty row `""` still runs reducer on empty array [].
    reducer_seen.clear()
    res = _map(pipeline, inputs, storage="dict", error_handling="continue")
    chunks, emb, summary = res["chunks"].output, res["emb"].output, res["summary"].output

    assert isinstance(chunks, RaggedArray)
    assert (chunks.error_parents, chunks.contains_error) == ((2,), True)
    assert isinstance(chunks[2], ErrorSnapshot)
    assert [chunks[0].tolist(), chunks[1].tolist(), chunks[3].tolist()] == [
        ["ok", "hi"],
        [],
        ["yes"],
    ]

    assert isinstance(emb, RaggedArray)
    assert emb.error_parents == (2,)
    assert isinstance(emb[2], PropagatedErrorSnapshot)
    assert [emb[0].tolist(), emb[1].tolist(), emb[3].tolist()] == [[2, 2], [], [3]]

    assert reducer_seen == [[2, 2], [], [3]]
    assert (summary[0], summary[1], summary[3]) == (4, 0, 3)
    assert isinstance(summary[2], PropagatedErrorSnapshot)
    assert isinstance(res["whole_count"].output, PropagatedErrorSnapshot)


def test_error_handling_continue_consumer_element_error() -> None:
    @pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
    def embed(chunks: str) -> int:
        if chunks == "BAD":
            msg = "bad chunk"
            raise ValueError(msg)
        return len(chunks)

    res = _map(
        Pipeline([_split_doc, embed, _sum_emb]),
        {"doc": ["good word", "ok BAD", "fine"]},
        storage="dict",
        error_handling="continue",
    )
    emb, summary = res["emb"].output, res["summary"].output
    assert emb.contains_error
    assert (emb[0].tolist(), emb[1, 0], emb[2].tolist()) == ([4, 4], 2, [4])
    assert isinstance(emb[1, 1], ErrorSnapshot)
    assert (summary[0], summary[2]) == (8, 4)
    assert isinstance(summary[1], PropagatedErrorSnapshot)


def test_continue_mode_ragged_join_with_failed_and_empty_parent() -> None:
    @pipefunc(output_name="left", mapspec="x[i] -> left[i, j*]")
    def prod_left(x: int) -> list[int]:
        if x == 0:
            msg = "left boom"
            raise ValueError(msg)
        return [x] * x

    @pipefunc(output_name="joined", mapspec="left[i, j*], right[i, j*] -> joined[i, j*]")
    def join(left: int, right: int) -> int:
        return left + right

    def _run_join(right_body: Any) -> RaggedArray:
        prod_right = pipefunc(output_name="right", mapspec="x[i] -> right[i, j*]")(right_body)
        pipe = Pipeline([prod_left, prod_right, join])
        return _map(pipe, {"x": [0, 2]}, storage="dict", error_handling="continue")["joined"].output

    # Surviving input empty on failed parent, or non-empty on failed parent: error propagates cleanly
    for right_fn in (lambda x: [x * 10] * x, lambda x: [99, 98, 97] if x == 0 else [x * 10] * x):
        joined = _run_join(right_fn)
        assert isinstance(joined, RaggedArray)
        assert joined.error_parents == (0,)
        assert isinstance(joined[0], PropagatedErrorSnapshot)
        assert "left" in joined[0].error_info
        assert joined[1].tolist() == [22, 22]

    # Valid-parent length mismatch must still raise ValueError
    with pytest.raises(ValueError, match="incompatible ragged layouts"):
        _run_join(lambda x: [1] * (x + 1))


@pytest.mark.parametrize("storage", _PERSIST_STORAGES)
def test_all_error_consumer_with_sibling_weights_axis(tmp_path: Path, storage: str) -> None:
    """All-error '?' consumer followed by v[i, j*, p], weights[p] -> w[i, j*, p] propagates all p."""
    scale = pipefunc(output_name="w", mapspec="v[i, j*, p], weights[p] -> w[i, j*, p]")(
        lambda v, weights: v * weights,
    )
    pipe = Pipeline([_make_dynamic_v(always_fail=True), scale])
    inputs = {"chunks": _ra(_CHUNKS_10_20), "weights": [2, 3]}
    res = _map(pipe, inputs, tmp_path, storage=storage, error_handling="continue")
    for w_out in (res["w"].output, load_outputs("w", run_folder=tmp_path)):
        assert isinstance(w_out, RaggedArray)
        assert w_out.shape == (2, None, 2)
        assert all(
            isinstance(w_out[i, 0, p], PropagatedErrorSnapshot) for i in range(2) for p in range(2)
        )


@pytest.mark.parametrize("storage", _PERSIST_STORAGES)
def test_all_error_reducers_with_and_without_weights_axis(tmp_path: Path, storage: str) -> None:
    """Reducers with sibling weights propagate all p; reducer without weights raises ValueError."""
    always_fail = _make_dynamic_v(always_fail=True)

    reduce_single = pipefunc(
        output_name="r_single",
        mapspec="v[i, :, p], weights[p] -> r_single[i, p]",
    )(lambda v, weights: int(np.sum(v)) * weights)
    reduce_multi = pipefunc(
        output_name="r_multi",
        mapspec="v[:, :, p], weights[p] -> r_multi[p]",
    )(lambda v, weights: v.total * weights)

    chunks = _ra(_CHUNKS_10_20)
    kw = _map_kw(storage, error_handling="continue")
    res = Pipeline([always_fail, reduce_single, reduce_multi]).map(
        {"chunks": chunks, "weights": [2, 3]},
        run_folder=tmp_path / "with_weights",
        **kw,
    )
    assert (res["r_single"].output.shape, res["r_multi"].output.shape) == ((2, 2), (2,))
    assert all(
        isinstance(res["r_single"].output[i, p], PropagatedErrorSnapshot)
        for i in range(2)
        for p in range(2)
    )
    assert all(isinstance(res["r_multi"].output[p], PropagatedErrorSnapshot) for p in range(2))

    # Reducer without any input providing `p` raises ValueError (not AssertionError)
    reduce_no_weights = pipefunc(
        output_name="r_unresolved",
        mapspec="v[i, :, p] -> r_unresolved[i, p]",
    )(
        lambda v: int(np.sum(v)),
    )

    with pytest.raises(ValueError, match="Cannot resolve external shape"):
        Pipeline([always_fail, reduce_no_weights]).map(
            {"chunks": chunks},
            run_folder=tmp_path / "no_weights",
            **kw,
        )


@pytest.mark.parametrize("storage", _PERSIST_STORAGES)
@pytest.mark.parametrize("return_results", [True, False])
def test_all_error_downstream_full_reducer_and_non_mapspec(
    tmp_path: Path,
    storage: str,
    return_results: bool,
) -> None:
    """Full all-error run with '?' propagates in-run to reducers & non-mapspec; disk reload is empty."""

    summarize = pipefunc(output_name="summary", mapspec="out[i, :, :, :] -> summary[i]")(
        lambda out: int(np.sum(out)),
    )
    non_mapspec_reader = pipefunc(output_name="whole")(lambda out: out.total)

    pipe = Pipeline([_make_k_failing_dynamic(fail_below=999), summarize, non_mapspec_reader])
    res = _map(
        pipe,
        {"chunks": _ra(_CHUNKS_1_23), "k": [0]},
        tmp_path,
        storage=storage,
        error_handling="continue",
        return_results=return_results,
    )
    if return_results:
        assert res["out"].output.contains_error
        assert all(isinstance(v, PropagatedErrorSnapshot) for v in res["summary"].output)
        assert isinstance(res["whole"].output, PropagatedErrorSnapshot)
    else:
        assert res == {}
    _assert_unresolved_out_on_disk(tmp_path, (3, 1, "?"), (2, None, 1, 0))

    loaded = load_all_outputs(tmp_path)
    _assert_empty_masked_ra(loaded["out"], (2, None, 1, 0))
    assert all(isinstance(v, PropagatedErrorSnapshot) for v in loaded["summary"])
    assert isinstance(loaded["whole"], PropagatedErrorSnapshot)


def test_read_unresolved_ragged_slice_matches_flat_reference() -> None:
    """read_unresolved_ragged_slice matches read_ragged_storage_flat(...)[key] across all modes."""
    read = read_unresolved_ragged_slice

    def _err(label: str) -> ErrorSnapshot:
        return ErrorSnapshot(lambda: None, ValueError(label), (), {})

    def _i(val: Any) -> np.ndarray:
        return np.array(val, dtype=np.intp)

    ea, eb, ec = _err("a"), _err("b"), _err("c")
    sl = slice(None)

    cases: list[tuple[DictArray, dict[int, Any] | None, list[list[tuple[Any, ...]]]]] = [
        # 1. Standard 1D ext + 1D unresolved int
        (
            DictArray(None, shape=(6,), internal_shape=("?",), shape_mask=(True, False)),
            {0: ea, 3: eb, 5: ec},
            [
                [(0, 0), (1, 0), (-1, 0), (3, sl), (2, sl), (3,), ()],
                [(slice(1, 5), sl), (slice(5, 0, -2), 0), (slice(2, 2), sl)],
                [(_i([5, 1, 3, 0, 5]), sl), (_i([-1, 0]), 0), (_i([]), sl), (_i(3), 0), (_i(2), 0)],
            ],
        ),
        # 2. Multi-dim ext + unresolved int
        (
            DictArray(None, shape=(4, 3), internal_shape=("?",), shape_mask=(True, True, False)),
            {0: ea, 5: eb, 11: ec},
            [
                [(0, 0, 0), (1, 2, 0), (1, 1, 0), (-1, -1, sl), (1, sl, sl), (sl, 2, 0)],
                [(slice(0, 3, 2), slice(2, 0, -1), sl), (_i([0, 3, 1]), 2, sl)],
                [(_i([0, 3]), sl, 0), (_i([[0, 1], [3, 2]]), _i([0, 2]), 0), (sl, _i([2, 0]), sl)],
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
            {1: ea, 4: eb},
            [
                [(0, 0, 1, 1), (0, 0, 0, 0), (sl, 2, sl, 0), (0, sl, sl, 1)],
                [(sl, slice(0, 2), 1, sl), (sl, _i([2, 0, 2]), sl, 0)],
                [(0, _i([0, 2]), sl, _i([1, 0])), (_i([0, 0]), slice(1, 3), sl, 0)],
            ],
        ),
        # 4. Empty ephemeral_errors (view_int '?' -> 0)
        (
            DictArray(None, shape=(4,), internal_shape=("?",), shape_mask=(True, False)),
            None,
            [[(0, sl), (slice(1, 3), sl), (_i([0, 2]), sl), (_i([]), sl)]],
        ),
        # 5. Unresolved external dim '?' -> 0
        (
            DictArray(None, shape=("?",), internal_shape=("?",), shape_mask=(True, False)),
            {0: ea},
            [[(sl, sl), (_i([]), sl)]],
        ),
    ]

    for storage, errs, key_groups in cases:
        for masked in (True, False):
            ref_flat = read_ragged_storage_flat(storage, ephemeral_errors=errs, masked=masked)
            for key in (k for grp in key_groups for k in grp):
                actual = read(storage, key, ephemeral_errors=errs, masked=masked)
                _assert_slice_matches_reference(actual, ref_flat[key], masked=masked)

    # Unresolved internal '?' integer index does not bounds-check against placeholder width 0/1
    s_dyn = DictArray(None, shape=(3,), internal_shape=("?",), shape_mask=(True, False))
    assert read(s_dyn, (0, 1), ephemeral_errors={0: ea}, masked=True) is ea
    assert read(s_dyn, (1, 1), ephemeral_errors={0: ea}, masked=True) is np.ma.masked
    assert read(s_dyn, (0, 1), ephemeral_errors=None, masked=True) is np.ma.masked
    assert read(s_dyn, (0, 1), ephemeral_errors=None, masked=False) is None

    sliced_dyn = read(s_dyn, (slice(0, 2), 1), ephemeral_errors={0: ea}, masked=True)
    assert isinstance(sliced_dyn, np.ma.MaskedArray)
    assert (sliced_dyn.shape, sliced_dyn.mask.tolist()) == ((2,), [False, True])
    assert sliced_dyn.data[0] is ea

    # Out-of-bounds IndexError still enforced on external dims and known integer internal dims
    for bad_key in [(3, 0), (-4, 0), (0, 0, 0), (_i([3]), 0)]:
        with pytest.raises(IndexError):
            read(s_dyn, bad_key, ephemeral_errors={0: ea}, masked=True)

    s_mix = DictArray(None, shape=(3,), internal_shape=("?", 2), shape_mask=(True, False, False))
    assert read(s_mix, (0, 5, 1), ephemeral_errors={0: ea}, masked=True) is ea
    bad_known_keys: list[tuple[int | slice, ...]] = [(0, 1, 2), (slice(0, 2), 1, 2)]
    for bad_known_key in bad_known_keys:
        with pytest.raises(IndexError):
            read(s_mix, bad_known_key, ephemeral_errors={0: ea}, masked=True)

    # Resolved storage fast-path (with and without pre-built flat array)
    s_res = DictArray(None, shape=(3,), internal_shape=(), shape_mask=(True,))
    for idx in range(3):
        s_res.dump((idx,), idx * 10)
    assert read(s_res, (1,)) == 10
    assert read(s_res, (slice(0, 2),), flat=s_res.to_array()).tolist() == [0, 10]
    # Unresolved '?' with integer ndarray key and no ephemeral errors
    idx_arr = read(s_dyn, (0, _i([0, 2])), ephemeral_errors=None, masked=True)
    assert isinstance(idx_arr, np.ma.MaskedArray)
    assert idx_arr.mask.tolist() == [True, True]


@pytest.mark.parametrize("return_results", [True, False])
def test_all_error_chain_is_linear_no_quadratic_flat_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    return_results: bool,
) -> None:
    """All-error '?' chain v[i, j*, :] -> w[i, j*] with N=1024 does O(1) cached flat reads."""
    from pipefunc.map import _ragged_io as ragged_io
    from pipefunc.map import _run_ragged as run_ragged

    n_parents, per_parent = 16, 64
    chunks_in = _ra([[p * per_parent + j for j in range(per_parent)] for p in range(n_parents)])
    assert chunks_in.total == 1024

    reduce_r = pipefunc(output_name="r", mapspec="v[i, :, :] -> r[i]")(lambda v: int(np.sum(v)))

    calls = {"count": 0}
    orig_flat = ragged_io.read_ragged_storage_flat

    def spy_flat(*args: Any, **kwargs: Any) -> np.ndarray:
        calls["count"] += 1
        return orig_flat(*args, **kwargs)

    monkeypatch.setattr(ragged_io, "read_ragged_storage_flat", spy_flat)
    monkeypatch.setattr(run_ragged, "read_ragged_storage_flat", spy_flat)

    pipe = Pipeline([_make_dynamic_v(always_fail=True), _sum_v_elem, reduce_r])
    res = _map(
        pipe,
        {"chunks": chunks_in},
        tmp_path,
        error_handling="continue",
        return_results=return_results,
    )

    # O(1) cached flat reads (one per downstream step, plus one for returned view if return_results)
    assert calls["count"] == (3 if return_results else 2)
    w_out, r_out = (
        (res["w"].output, res["r"].output)
        if return_results
        else load_outputs("w", "r", run_folder=tmp_path)
    )
    assert isinstance(w_out, RaggedArray)
    assert w_out.total == 1024
    assert all(isinstance(x, PropagatedErrorSnapshot) for x in w_out.flat_data)
    assert len(r_out) == n_parents
    assert all(isinstance(x, PropagatedErrorSnapshot) for x in r_out)


# ===========================================================================
# 2. Core Resume Validation, Layout Checks & RunInfo Persistence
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

    pipeline = Pipeline([split, embed, _sum_emb])
    inputs = {"doc": ["ok fine", "BOOM last"]}

    with pytest.raises(RuntimeError, match="transient failure"):
        _map(pipeline, inputs, tmp_path)
    assert calls == {"split": 2, "embed": 3}

    # Resume with failure cleared: producer and completed consumer items must not rerun
    should_fail["flag"] = False
    resumed = _map(pipeline, inputs, tmp_path, resume=True)
    assert calls == {"split": 2, "embed": 5}
    assert resumed["emb"].output.to_list() == [[2, 4], [4, 4]]
    assert resumed["summary"].output.tolist() == [6, 8]

    # Full resume on completed run does zero extra work
    resumed_again = _map(pipeline, inputs, tmp_path, resume=True)
    assert calls == {"split": 2, "embed": 5}
    assert resumed_again["summary"].output.tolist() == [6, 8]


def test_resume_legacy_run_info_without_ragged_layouts(tmp_path: Path) -> None:
    pipeline = Pipeline([pipefunc(output_name="y", mapspec="x[i] -> y[i]")(lambda x: 2 * x)])
    _map(pipeline, {"x": [1, 2, 3]}, tmp_path)

    info_path = RunInfo.path(tmp_path)
    raw = json.loads(info_path.read_text())
    raw.pop("ragged_layouts", None)
    info_path.write_text(json.dumps(raw))

    assert RunInfo.load(tmp_path).ragged_layouts == {}
    assert _map(pipeline, {"x": [1, 2, 3]}, tmp_path, resume=True)["y"].output.tolist() == [2, 4, 6]


def test_run_info_ragged_dependents_backward_compat_and_regular_omits_keys(tmp_path: Path) -> None:
    """Stripping ragged_dependents loads as {}, regular runs omit ragged keys, and load() does not rewrite."""
    sum_v = pipefunc(output_name="w", mapspec="v[i, :, :] -> w[i]")(lambda v: int(np.sum(v)))
    rf_ragged = tmp_path / "ragged"
    _map(Pipeline([_make_dynamic_v(), sum_v]), {"chunks": _ra([[10]])}, rf_ragged)
    info_path = RunInfo.path(rf_ragged)
    raw = json.loads(info_path.read_text())
    assert raw["ragged_dependents"] == {"chunks": ["v", "w"], "v": ["w"]}
    raw.pop("ragged_dependents")
    info_path.write_text(json.dumps(raw, indent=4))
    assert RunInfo.load(rf_ragged).ragged_dependents == {}

    inc = pipefunc(output_name="y", mapspec="x[i] -> y[i]")(lambda x: x + 1)
    rf_regular = tmp_path / "regular"
    Pipeline([inc]).map({"x": [1, 2, 3]}, run_folder=rf_regular, parallel=False)
    reg_path = RunInfo.path(rf_regular)
    raw_before = reg_path.read_text()
    data = json.loads(raw_before)
    assert "ragged_layouts" not in data
    assert "ragged_dependents" not in data

    mtime_before = reg_path.stat().st_mtime_ns
    loaded = RunInfo.load(rf_regular)
    assert (loaded.ragged_layouts, loaded.ragged_dependents) == ({}, {})
    assert (reg_path.read_text(), reg_path.stat().st_mtime_ns) == (raw_before, mtime_before)


def test_atomic_writes_ragged_offsets_and_run_info(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-write failures preserve existing ragged_offsets.npz and run_info.json with no temp leaks."""
    _map(Pipeline([_split_doc]), {"doc": ["a b", "c"]}, tmp_path)

    offsets_path, info_path = tmp_path / "ragged_offsets.npz", tmp_path / "run_info.json"
    orig_offsets = load_ragged_offsets(offsets_path)
    orig_info_text = info_path.read_text()
    loaded_info = RunInfo.load(tmp_path)

    def _boom(msg: str) -> Any:
        def _raise(*_a: Any, **_kw: Any) -> None:
            raise OSError(msg)

        return _raise

    monkeypatch.setattr(np, "savez", _boom("simulated disk failure during savez"))
    with pytest.raises(OSError, match="simulated disk failure during savez"):
        save_ragged_offsets(loaded_info.ragged_layouts, offsets_path)
    assert np.array_equal(load_ragged_offsets(offsets_path)["chunks"], orig_offsets["chunks"])
    assert not list(tmp_path.glob(".ragged_offsets.*"))

    monkeypatch.undo()
    monkeypatch.setattr(json, "dump", _boom("simulated disk failure during json.dump"))
    with pytest.raises(OSError, match="simulated disk failure during json.dump"):
        loaded_info.dump()
    assert info_path.read_text() == orig_info_text
    assert RunInfo.load(tmp_path).ragged_layouts == loaded_info.ragged_layouts
    assert not list(tmp_path.glob(".run_info.*"))


def test_update_shape_in_store_preserves_resolved_internal_dims() -> None:
    """_update_shape_in_store preserves already-resolved internal dims and its cached property."""
    arr = DictArray(folder=None, shape=(2,), internal_shape=(3,), shape_mask=(True, False))
    _ = arr.resolved_shape
    assert "resolved_shape" in arr.__dict__
    _update_shape_in_store((2, "?"), (True, False), {"v": arr}, "v")
    assert arr.internal_shape == (3,)
    assert "resolved_shape" in arr.__dict__


def test_shared_memory_dict_resume_check_avoids_manager_and_empty_dict_false_positive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DictArray/SharedMemoryDictArray resume check reads pickle directly without Manager()."""
    rf = tmp_path / "run"
    pipe = Pipeline([_make_dynamic_v(), _v_width])
    _map(
        pipe,
        {"chunks": _ra([[], [10]])},
        rf,
        storage="dict",
        persist_memory=False,
        fixed_indices={"i": 0},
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
    assert _persisted_output_has_data(old, "width", specs) is False
    pf_dump({}, dict_path)
    assert _persisted_output_has_data(old, "width", specs) is False
    pf_dump({(0,): 0}, dict_path)
    assert _persisted_output_has_data(old, "width", specs) is True


def test_resume_refuses_layout_or_length_mismatch(tmp_path: Path) -> None:
    double = pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")(
        lambda chunks: chunks * 2,
    )
    pipeline = Pipeline([double])
    _map(pipeline, {"chunks": [[1, 2], [3]]}, tmp_path)

    # Same total (3) and parent_shape (2,), different CSR offsets ([2, 1] vs [1, 2])
    with pytest.raises(ValueError, match="offsets"):
        _map(pipeline, {"chunks": [[1], [2, 3]]}, tmp_path, resume=True, resume_validation="skip")

    # Different parent_shape
    with pytest.raises(ValueError, match=r"parent_shape|Shapes"):
        _map(pipeline, {"chunks": [[1], [2], [3]]}, tmp_path, resume=True, resume_validation="skip")


def test_resume_refuses_expanding_fixed_indices(tmp_path: Path) -> None:
    calls = {"chunks": 0, "doubled": 0}
    pipeline = _make_chunks_doubled_pipeline(calls=calls)

    res1 = _map(pipeline, {"x": [1, 2]}, tmp_path, fixed_indices={"i": 0})
    assert (res1["chunks"].output.to_list(), res1["doubled"].output.to_list()) == (
        [[1], []],
        [[2], []],
    )
    assert calls["chunks"] == 1

    # Same subset resumes cleanly without recomputing
    res2 = _map(pipeline, {"x": [1, 2]}, tmp_path, fixed_indices={"i": 0}, resume=True)
    assert (res2["doubled"].output.to_list(), calls["chunks"]) == ([[2], []], 1)

    # Expanding parents (full or different uncomputed parent) must raise
    for fixed_indices in (None, {"i": 1}):
        with pytest.raises(ValueError, match="expanded `fixed_indices`"):
            _map(pipeline, {"x": [1, 2]}, tmp_path, fixed_indices=fixed_indices, resume=True)


_MEM_DISK_STORAGE = {"chunks": "dict", "doubled": "file_array"}


@pytest.mark.parametrize(
    ("storage", "x_vals", "resume_fixed", "expected_calls", "expected_offsets", "expected_disk"),
    [
        ("file_array", [1, 2], {"i": 1}, {"chunks": 2, "doubled": 3}, [0, 1, 3], [[2], [4, 4]]),
        (_MEM_DISK_STORAGE, [1, 2], None, {"chunks": 4, "doubled": 3}, [0, 1, 3], [[2], [4, 4]]),
        (_MEM_DISK_STORAGE, [0, 2], {"i": 1}, {"chunks": 3, "doubled": 2}, [0, 0, 2], [[], [4, 4]]),
    ],
    ids=[
        "disk-narrowed-reuses-layout",
        "in-memory-full-reuses-downstream",
        "in-memory-zero-length-omitted-parent",
    ],
)
def test_resume_producer_layout_reuse(
    tmp_path: Path,
    storage: str | dict[str, str],
    x_vals: list[int],
    resume_fixed: dict[str, int] | None,
    expected_calls: dict[str, int],
    expected_offsets: list[int],
    expected_disk: list[list[int]],
) -> None:
    """Disk-backed and compatible in-memory producers reuse persisted layouts & downstream outputs."""
    calls = {"chunks": 0, "doubled": 0}
    pipeline = _make_chunks_doubled_pipeline(calls=calls)
    kw: dict[str, Any] = {"storage": storage, "persist_memory": False}

    assert (
        _map(pipeline, {"x": x_vals}, tmp_path, **kw)["doubled"].output.to_list() == expected_disk
    )
    res2 = _map(pipeline, {"x": x_vals}, tmp_path, resume=True, fixed_indices=resume_fixed, **kw)
    assert calls == expected_calls
    assert res2["chunks"].output.layout.offsets.tolist() == expected_offsets
    assert res2["doubled"].output.layout.offsets.tolist() == expected_offsets
    if resume_fixed is None:
        assert res2["doubled"].output.to_list() == expected_disk
    else:
        assert res2["doubled"].output[1].tolist() == [4, 4]
    assert load_outputs("doubled", run_folder=tmp_path).to_list() == expected_disk


@pytest.mark.parametrize(
    ("resume_fixed", "drift_mode", "match", "expected_chunk_calls"),
    [
        pytest.param({"i": 1}, False, "CSR offsets", 2, id="narrowed-fixed-indices"),
        pytest.param(None, True, "does not match persisted layout", 4, id="nondeterministic-drift"),
    ],
)
def test_resume_in_memory_producer_mismatch_fails_without_corruption(
    tmp_path: Path,
    resume_fixed: dict[str, int] | None,
    drift_mode: bool,
    match: str,
    expected_chunk_calls: int,
) -> None:
    """Incompatible unpersisted dict producer resume fails without corrupting persisted layout/data."""
    calls = {"chunks": 0, "doubled": 0}
    mode = {"run": 1}
    pipeline = _make_chunks_doubled_pipeline(calls=calls, mode=mode)
    kw: dict[str, Any] = {
        "storage": {"chunks": "dict", "doubled": "file_array"},
        "persist_memory": False,
    }

    assert _map(pipeline, {"x": [1, 2]}, tmp_path, **kw)["doubled"].output.to_list() == [
        [2],
        [4, 4],
    ]
    if drift_mode:
        mode["run"] = 2
    with pytest.raises(ValueError, match=match):
        _map(pipeline, {"x": [1, 2]}, tmp_path, resume=True, fixed_indices=resume_fixed, **kw)

    assert calls["chunks"] == expected_chunk_calls
    assert RunInfo.load(tmp_path).ragged_layouts["chunks"].offsets.tolist() == [0, 1, 3]
    assert load_outputs("doubled", run_folder=tmp_path).to_list() == [[2], [4, 4]]


# ===========================================================================
# 3. Atomic Staging & Crash Recovery
# ===========================================================================


def test_staging_outside_outputs_no_sibling_collision(tmp_path: Path) -> None:
    sibling = pipefunc(
        output_name="__ragged_staging_chunks",
        mapspec="doc[i] -> __ragged_staging_chunks[i]",
    )(lambda doc: len(doc))
    _map(Pipeline([_split_doc, sibling]), {"doc": ["a b", "c"]}, tmp_path, return_results=False)
    chunks, sib = load_outputs("chunks", "__ragged_staging_chunks", run_folder=tmp_path)
    assert isinstance(chunks, RaggedArray)
    assert (chunks.to_list(), sib.tolist()) == ([["a", "b"], ["c"]], [3, 1])
    assert not (tmp_path / "_ragged_staging").exists()


def test_atomic_staging_failure_and_resume(tmp_path: Path) -> None:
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
        _map(pipeline, {"x": [0, 1]}, tmp_path, return_results=False)

    staging_root = tmp_path / "_ragged_staging"
    assert staging_root.exists()
    assert [p.name for p in staging_root.rglob("*.cloudpickle")] == ["0.cloudpickle"]
    assert list(staging_root.rglob("*.tmp")) == []

    fail_flag["fail"] = False
    _map(pipeline, {"x": [0, 1]}, tmp_path, return_results=False, resume=True)
    assert calls == [0, 1, 1]
    chunks = load_outputs("chunks", run_folder=tmp_path)
    assert isinstance(chunks, RaggedArray)
    assert chunks.to_list() == [[0, 1], [10, 11]]
    assert not staging_root.exists()


def test_completed_producer_resume_cleans_leftover_staging(tmp_path: Path) -> None:
    """Completed ragged producer resume cleans up leftover staging directories."""
    pipeline = Pipeline([_split_doc])
    inputs = {"doc": ["a b", "c"]}
    _map(pipeline, inputs, tmp_path, return_results=False)

    staging_dir = ragged_staging_dir(tmp_path, ("chunks",))
    stage_producer_parent(staging_dir, 0, {"chunks": (["a", "b"], False)}, {})
    assert staging_dir.exists()

    res = _map(pipeline, inputs, tmp_path, return_results=True, resume=True)
    assert res["chunks"].output.to_list() == [["a", "b"], ["c"]]
    assert not staging_dir.exists()


@pytest.mark.parametrize("return_results", [True, False])
@pytest.mark.parametrize("mode", ["seq", "thread", "process"])
def test_mixed_producer_drift_preserves_regular_storage_and_cleans_staging(
    tmp_path: Path,
    return_results: bool,
    mode: str,
) -> None:
    """Repair resume with drifted ragged lengths leaves regular count storage untouched."""
    mode_file = tmp_path / "mode.txt"
    mode_file.write_text("initial", encoding="utf-8")
    run_folder = tmp_path / "run"

    pipeline = Pipeline([_mixed_producer_with_drift])
    inputs = {"x": [1, 2], "mode_file": str(mode_file)}
    _map(pipeline, inputs, run_folder, return_results=return_results)

    orig_chunks, orig_count = load_outputs("chunks", "count", run_folder=run_folder)
    assert (orig_chunks.to_list(), orig_count.tolist()) == ([[10], [20, 21]], [101, 202])

    # Delete ONLY ragged storage to force a repair resume while count remains persisted
    shutil.rmtree(run_folder / "outputs" / "chunks")
    mode_file.write_text("drift", encoding="utf-8")

    ex_cm: Any = (
        contextlib.nullcontext(None)
        if mode == "seq"
        else (ThreadPoolExecutor if mode == "thread" else ProcessPoolExecutor)(max_workers=2)
    )
    with ex_cm as ex, pytest.raises(ValueError, match="does not match persisted layout"):
        pipeline.map(
            inputs,
            run_folder=run_folder,
            storage="file_array",
            resume=True,
            return_results=return_results,
            parallel=ex is not None,
            executor=ex,
        )

    assert load_outputs("count", run_folder=run_folder).tolist() == [101, 202]
    assert not (run_folder / "_ragged_staging").exists()


def test_mixed_producer_crash_recovery_reuses_staged_bundle(tmp_path: Path) -> None:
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
        _map(pipeline, {"x": [0, 1]}, run1_dir, return_results=False)

    assert (ragged_staging_dir(run1_dir, ("chunks", "count")) / "0.cloudpickle").is_file()
    count_dir = run1_dir / "outputs" / "count"
    assert not count_dir.exists() or not any(count_dir.rglob("*.cloudpickle"))

    fail_flag["fail"] = False
    _map(pipeline, {"x": [0, 1]}, run1_dir, return_results=False, resume=True)
    chunks, count = load_outputs("chunks", "count", run_folder=run1_dir)
    assert (calls, chunks.to_list(), count.tolist()) == ([0, 1, 1], [[0], [10, 11]], [100, 200])
    assert not (run1_dir / "_ragged_staging").exists()

    # Part 2: Direct pre-staging via stage_producer_parent with count absent from regular storage
    calls2: list[int] = []

    @pipefunc(output_name=("chunks", "count"), mapspec="x[i] -> chunks[i, j*], count[i]")
    def produce2(x: int) -> tuple[list[int], int]:
        calls2.append(x)
        return [x * 5, x * 5 + 1], x * 10

    run2_dir = tmp_path / "prestaged_run"
    pipeline2 = Pipeline([produce2])
    RunInfo.create(run2_dir, pipeline2, {"x": [0, 2]}, storage="file_array", resume=False)
    stage_producer_parent(
        ragged_staging_dir(run2_dir, ("chunks", "count")),
        0,
        {"chunks": ([100, 101], False)},
        {"count": 777},
    )
    assert not (run2_dir / "outputs" / "count").exists()

    _map(pipeline2, {"x": [0, 2]}, run2_dir, return_results=False, resume=True)
    chunks2, count2 = load_outputs("chunks", "count", run_folder=run2_dir)
    assert (calls2, chunks2.to_list(), count2.tolist()) == ([2], [[100, 101], [10, 11]], [777, 20])
    assert not (run2_dir / "_ragged_staging").exists()


def test_resume_detects_staged_downstream_producer_bundles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resume fails fast if a downstream ragged producer staged bundles from an unresolved '?' upstream."""
    from pipefunc.map import _run_ragged as run_ragged

    failing = {"flag": True}

    produce_rows = pipefunc(output_name="rows", mapspec="v[i, :, :] -> rows[i, k*]")(
        lambda v: [int(v.size)],
    )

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

    pipeline = Pipeline([_make_dynamic_v(failing, second_elem="inc"), produce_rows])
    inputs = {"chunks": _ra([[1], []])}
    kw: dict[str, Any] = {"return_results": False, "error_handling": "continue"}
    with pytest.raises(RuntimeError, match="simulated crash mid-staging"):
        _map(pipeline, inputs, tmp_path, **kw)
    assert (ragged_staging_dir(tmp_path, ("rows",)) / "0.cloudpickle").exists()

    monkeypatch.undo()
    failing["flag"] = False
    with pytest.raises(ValueError, match="already has persisted results"):
        _map(pipeline, inputs, tmp_path, resume=True, **kw)


# ===========================================================================
# 4. Unresolved Dynamic Internal Shapes ('?') & All-Error Defer/Resume
# ===========================================================================


@pytest.mark.parametrize("storage", _PERSIST_STORAGES)
def test_dynamic_internal_shape_zero_selected_work_and_partial_resume(
    tmp_path: Path,
    storage: str,
) -> None:
    pipeline = _make_dynamic_expand_pipeline(list_width3=True)
    kw: dict[str, Any] = {"storage": storage, "persist_memory": False}
    rf_empty = None if storage == "dict" else tmp_path / f"{storage}_empty"
    out_empty = _map(pipeline, {"x": [1, 2], "v": []}, rf_empty, **kw)["out"].output
    assert isinstance(out_empty, RaggedArray)
    assert (out_empty.total, out_empty.shape, out_empty.flat_data.shape) == (
        3,
        (0, 2, None, 0),
        (3, 0, 0),
    )

    rf_fixed = None if storage == "dict" else tmp_path / f"{storage}_fixed"
    inputs = {"x": [1, 2], "v": [10, 20]}
    out_fixed = _map(pipeline, inputs, rf_fixed, fixed_indices={"k": slice(0, 0)}, **kw)[
        "out"
    ].output
    assert isinstance(out_fixed, RaggedArray)
    assert (out_fixed.total, out_fixed.shape) == (3, (2, 2, None, 0))

    if rf_fixed is not None:
        assert RunInfo.load(rf_fixed).resolved_shapes["out"] == (3, 2, "?")
        out_res = _map(pipeline, inputs, rf_fixed, fixed_indices={"k": 0}, resume=True, **kw)[
            "out"
        ].output
        assert isinstance(out_res, RaggedArray)
        assert out_res.shape == (2, 2, None, 3)
        assert out_res[0, 0].tolist() == [[10, 11, 12]]
        assert out_res[0, 1].tolist() == [[10, 11, 12], [11, 12, 13]]


@pytest.mark.parametrize("storage", _PERSIST_STORAGES)
def test_unresolved_dynamic_internal_shape_empty_broadcast_and_reducer(
    tmp_path: Path,
    storage: str,
) -> None:
    """Empty broadcast dim + internal_shape='?': map(), load_outputs(), load_all_outputs(), reducer."""
    pipeline = _make_dynamic_expand_pipeline(with_reducer=True)
    res = _map(pipeline, {"x": [1, 2], "v": []}, tmp_path, storage=storage)
    assert res["summary"].output.tolist() == [(0, 1, 0), (0, 2, 0)]
    _, loaded_all = _assert_out_shape_on_disk(tmp_path, res, (3, 0, "?"), (0, 2, None, 0))
    assert loaded_all["summary"].tolist() == [(0, 1, 0), (0, 2, 0)]


@pytest.mark.parametrize("storage", _PERSIST_STORAGES)
def test_unresolved_dynamic_internal_shape_empty_fixed_slice_then_full_resume(
    tmp_path: Path,
    storage: str,
) -> None:
    """Nonempty v + fixed_indices={'k': slice(0, 0)} + internal_shape='?', then resume real work."""
    pipeline = _make_dynamic_expand_pipeline()
    inputs = {"x": [1, 2], "v": [10, 20]}

    res1 = _map(pipeline, inputs, tmp_path, storage=storage, fixed_indices={"k": slice(0, 0)})
    _assert_out_shape_on_disk(tmp_path, res1, (3, 2, "?"), (2, 2, None, 0))

    res2 = _map(pipeline, inputs, tmp_path, storage=storage, resume=True)
    loaded2, _ = _assert_out_shape_on_disk(tmp_path, res2, (3, 2, 2), (2, 2, None, 2))
    assert (loaded2[0, 0].tolist(), loaded2[1, 1].tolist()) == ([[11, -9]], [[22, -18], [22, -18]])


@pytest.mark.parametrize("storage", _PERSIST_STORAGES)
def test_all_error_dynamic_internal_shape_defers_and_resolves_on_resume(
    tmp_path: Path,
    storage: str,
) -> None:
    """Single-step all-error '?' resolves cleanly on resume; persisted downstream errors reject resume."""
    calls: list[tuple[int, int]] = []
    compute = _make_k_failing_dynamic(calls)
    inputs = {"chunks": _ra(_CHUNKS_1_23), "k": [0, 1]}
    kw = _map_kw(storage, error_handling="continue")

    # Part A: single-step compute (no persisted downstream PropagatedErrorSnapshot) resumes cleanly
    single_dir = tmp_path / "single"
    pipe_single = Pipeline([compute])
    res1 = pipe_single.map(inputs, run_folder=single_dir, fixed_indices={"k": 0}, **kw)
    assert res1["out"].output.contains_error
    _assert_unresolved_out_on_disk(
        single_dir,
        (3, 2, "?"),
        (2, None, 2, 0),
        check_status=storage != "dict",
    )

    # Run 2: resume with k=1 resolves true width=2
    calls.clear()
    res2 = pipe_single.map(inputs, run_folder=single_dir, resume=True, fixed_indices={"k": 1}, **kw)
    assert (len(calls), res2["out"].output.shape) == (3, (2, None, 2, 2))
    assert (res2["out"].output[0, :, 1].tolist(), res2["out"].output[1, :, 1].tolist()) == (
        [[1, 2]],
        [[2, 3], [3, 4]],
    )
    assert RunInfo.load(single_dir).resolved_shapes["out"] == (3, 2, 2)

    # Run 3: full resume re-runs ONLY missing k=0 slice into the resolved width=2 storage
    calls.clear()
    res3 = pipe_single.map(inputs, run_folder=single_dir, resume=True, **kw)
    assert (calls, res3["out"].output.shape) == ([(1, 0), (2, 0), (3, 0)], (2, None, 2, 2))
    loaded3 = load_outputs("out", run_folder=single_dir)
    assert loaded3.shape == (2, None, 2, 2)
    assert (loaded3[0, :, 1].tolist(), loaded3[1, :, 1].tolist()) == ([[1, 2]], [[2, 3], [3, 4]])
    assert all(
        isinstance(loaded3[pi, j, 0, p], ErrorSnapshot)
        for pi, rlen in enumerate((1, 2))
        for j in range(rlen)
        for p in range(2)
    )

    # Part B: downstream persisting PropagatedErrorSnapshot rejects resume=True
    _assert_downstream_all_error_rejects(
        Pipeline([compute, _sum_dynamic_out]),
        inputs,
        tmp_path / "downstream",
        **kw,
    )


@pytest.mark.parametrize("storage", _DISK_STORAGES)
def test_repeated_all_error_stays_unresolved_until_full_resume(
    tmp_path: Path,
    storage: str,
) -> None:
    """Repeated all-error runs stay pending/unresolved on disk; full resume resolves width=3."""
    calls: list[int] = []
    pipeline = Pipeline([_make_k_failing_dynamic(calls, fail_below=2, width=3, record_k_only=True)])
    inputs = {"chunks": _ra(_CHUNKS_1_23), "k": [0, 1, 2]}
    kw = _map_kw(storage, error_handling="continue")

    assert pipeline.map(inputs, run_folder=tmp_path, fixed_indices={"k": 0}, **kw)[
        "out"
    ].output.contains_error
    _assert_unresolved_out_on_disk(
        tmp_path,
        (3, 3, "?"),
        (2, None, 3, 0),
        check_status=True,
        expect_pending=True,
    )

    res2 = pipeline.map(inputs, run_folder=tmp_path, resume=True, fixed_indices={"k": 1}, **kw)
    assert res2["out"].output.contains_error
    _assert_unresolved_out_on_disk(tmp_path, (3, 3, "?"), (2, None, 3, 0))

    calls.clear()
    res3 = pipeline.map(inputs, run_folder=tmp_path, resume=True, **kw)
    assert sorted(calls) == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert res3["out"].output.shape == (2, None, 3, 3)
    assert (res3["out"].output[0, :, 2].tolist(), res3["out"].output[1, :, 2].tolist()) == (
        [[1, 2, 3]],
        [[2, 3, 4], [3, 4, 5]],
    )
    assert isinstance(res3["out"].output[0, 0, 0, 2], ErrorSnapshot)
    assert isinstance(res3["out"].output[1, 1, 1, 2], ErrorSnapshot)

    loaded = load_outputs("out", run_folder=tmp_path)
    assert (loaded.shape, loaded[1, :, 2].tolist()) == ((2, None, 3, 3), [[2, 3, 4], [3, 4, 5]])
    assert isinstance(loaded[0, 0, 0, 0], ErrorSnapshot)
    assert isinstance(loaded[1, 0, 1, 2], ErrorSnapshot)


@pytest.mark.parametrize("storage", _DISK_STORAGES)
@pytest.mark.parametrize("executor_cls", [ThreadPoolExecutor, ProcessPoolExecutor])
def test_parallel_return_results_false_all_error_then_resume(
    tmp_path: Path,
    storage: str,
    executor_cls: type[ThreadPoolExecutor | ProcessPoolExecutor],
) -> None:
    """Parallel + return_results=False resolves single-step on resume and rejects stale downstream."""
    pipe_single = Pipeline([_fail_at_k0_dynamic])
    pipe_down = Pipeline([_fail_at_k0_dynamic, _sum_dynamic_out])
    inputs = {"chunks": _ra(_CHUNKS_1_23), "k": [0, 1]}
    single_dir, down_dir = tmp_path / "single", tmp_path / "downstream"

    with executor_cls(max_workers=2) as executor:
        kw: dict[str, Any] = {
            "storage": storage,
            "error_handling": "continue",
            "parallel": True,
            "executor": executor,
            "return_results": False,
        }
        assert pipe_single.map(inputs, run_folder=single_dir, fixed_indices={"k": 0}, **kw) == {}
        _assert_unresolved_out_on_disk(single_dir, (3, 2, "?"), (2, None, 2, 0), check_status=True)
        fixed_cases: tuple[dict[str, int | slice] | None, ...] = ({"k": 1}, None)
        for fixed in fixed_cases:
            r = pipe_single.map(
                inputs,
                run_folder=single_dir,
                resume=True,
                fixed_indices=fixed,
                **kw,
            )
            assert r == {}

        _assert_downstream_all_error_rejects(pipe_down, inputs, down_dir, **kw)

    assert RunInfo.load(single_dir).resolved_shapes["out"] == (3, 2, 2)
    assert not (single_dir / "_ragged_pending_errors").exists()
    loaded = load_outputs("out", run_folder=single_dir)
    assert loaded.shape == (2, None, 2, 2)
    assert (loaded[0, :, 1].tolist(), loaded[1, :, 1].tolist()) == ([[1, 2]], [[2, 3], [3, 4]])
    assert isinstance(loaded[0, 0, 0, 0], ErrorSnapshot)
    assert isinstance(loaded[1, 1, 0, 1], ErrorSnapshot)


def test_dict_persist_memory_downstream_abort_then_resume(tmp_path: Path) -> None:
    """Mid-run BaseException abort after unresolved '?' dict step still resumes cleanly."""

    class _SimulatedAbort(BaseException):
        pass

    abort_downstream = {"abort": True}

    @pipefunc(output_name="abort_step", mapspec="k[k] -> abort_step[k]")
    def abort_after_compute(k: int) -> int:
        if abort_downstream["abort"]:
            msg = "downstream abort"
            raise _SimulatedAbort(msg)
        return k + 1

    inputs = {"chunks": _ra(_CHUNKS_1_23), "k": [0, 1]}
    pipeline = Pipeline([_make_k_failing_dynamic(second_offset=10), abort_after_compute])
    kw = _map_kw("dict", error_handling="continue")

    with pytest.raises(_SimulatedAbort, match="downstream abort"):
        pipeline.map(inputs, run_folder=tmp_path, fixed_indices={"k": 0}, **kw)
    assert not (tmp_path / "_ragged_pending_errors").exists()
    assert RunInfo.load(tmp_path).resolved_shapes["out"] == (3, 2, "?")

    abort_downstream["abort"] = False
    res = pipeline.map(inputs, run_folder=tmp_path, resume=True, fixed_indices={"k": 1}, **kw)
    assert res["out"].output.shape == (2, None, 2, 2)
    assert (res["out"].output[0, :, 1].tolist(), res["out"].output[1, :, 1].tolist()) == (
        [[1, 11]],
        [[2, 12], [3, 13]],
    )
    assert res["abort_step"].output[1] == 2


def test_deferred_zarr_error_overwrites_stale_sibling(tmp_path: Path) -> None:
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
    inputs = {"chunks": _ra([[5]])}
    kw = _map_kw("zarr_file_array", internal_shapes={"v": "?", "b": 2}, error_handling="continue")

    res1 = pipeline.map(inputs, run_folder=tmp_path, **kw)
    assert isinstance(res1["v"].output[0, 0, 0], ErrorSnapshot)
    assert res1["b"].output[0].tolist() == [[5, 6]]

    phase["n"] = 2
    res2 = pipeline.map(inputs, run_folder=tmp_path, resume=True, **kw)
    assert res2["v"].output[0].tolist() == [[5, 10]]
    assert all(isinstance(x, ErrorSnapshot) for x in res2["b"].output[0, 0])

    b_loaded = load_outputs("b", run_folder=tmp_path)
    assert isinstance(b_loaded, RaggedArray)
    assert all(isinstance(x, ErrorSnapshot) for x in b_loaded[0, 0])


# ===========================================================================
# 5. Stale Downstream Rejection & Sibling/Dependent Scoping
# ===========================================================================


@pytest.mark.parametrize("storage", _PERSIST_STORAGES)
@pytest.mark.parametrize("downstream_shape", [None, (2,)], ids=["scalar", "fixed-internal-shape"])
def test_reject_resume_with_persisted_downstream_propagated_errors(
    tmp_path: Path,
    storage: str,
    downstream_shape: tuple[int, ...] | None,
) -> None:
    """Reject resume=True without mutating disk when unresolved '?' has persisted downstream errors."""
    failing = {"flag": True}
    if downstream_shape is None:
        consume_w: Any = _sum_v_elem
        expected_w: list[Any] = [[30], [60]]
    else:

        @pipefunc(
            output_name="w",
            mapspec="v[i, j*, :] -> w[i, j*, q]",
            internal_shape=downstream_shape,
        )
        def consume_w(v: np.ndarray) -> np.ndarray:
            total = int(np.sum(v))
            return np.array([total, total + 1])

        expected_w = [[[30, 31]], [[60, 61]]]

    pipeline = Pipeline([_make_dynamic_v(failing), consume_w])
    inputs = {"chunks": _ra(_CHUNKS_10_20)}
    kw = _map_kw(storage, error_handling="continue")

    res1 = pipeline.map(inputs, run_folder=tmp_path, **kw)
    assert res1["v"].output.contains_error
    assert all(isinstance(x, PropagatedErrorSnapshot) for x in res1["w"].output.flat_data.ravel())
    assert RunInfo.load(tmp_path).resolved_shapes["v"] == (2, "?")

    failing["flag"] = False
    match = r"'v'.*unresolved dynamic shape.*'w'.*persisted results"
    _assert_resume_rejected_unchanged(pipeline, inputs, tmp_path, match, **kw)

    res_fresh = pipeline.map(inputs, run_folder=tmp_path, resume=False, **kw)
    assert res_fresh["v"].output.to_list() == [[[10, 20]], [[20, 40]]]
    assert res_fresh["w"].output.to_list() == expected_w


def test_reject_resume_transitive_downstream(tmp_path: Path) -> None:
    """Reject resume across transitive unresolved chain v -> w(internal_shape='?') -> z."""
    inputs = {"chunks": _ra(_CHUNKS_10_20)}
    failing = {"flag": True}

    make_w = pipefunc(output_name="w", mapspec="v[i, j*, :] -> w[i, j*, q]", internal_shape="?")(
        lambda v: v * 2,
    )
    make_z = pipefunc(output_name="z", mapspec="w[i, j*, :] -> z[i, j*]")(lambda w: int(np.sum(w)))

    pipeline = Pipeline([_make_dynamic_v(failing, second_elem="inc"), make_w, make_z])
    kw = _map_kw("file_array", error_handling="continue")
    pipeline.map(inputs, run_folder=tmp_path, **kw)
    ri = RunInfo.load(tmp_path)
    assert (ri.resolved_shapes["v"], ri.resolved_shapes["w"]) == ((2, "?"), (2, "?"))

    failing["flag"] = False
    _assert_resume_rejected_unchanged(
        pipeline,
        inputs,
        tmp_path,
        r"'v'.*'z'.*persisted results",
        resume_validations=("auto",),
        **kw,
    )


def test_reject_resume_non_mapspec_downstream_and_subpipeline(tmp_path: Path) -> None:
    """Reject resume for non-mapspec downstream (v -> whole), including output_names=['v']."""
    inputs = {"chunks": _ra(_CHUNKS_10_20)}
    failing = {"flag": True}

    consume_whole = pipefunc(output_name="whole")(lambda v: v.total)

    pipeline = Pipeline([_make_dynamic_v(failing, second_elem="inc"), consume_whole])
    kw = _map_kw("file_array", error_handling="continue")
    res1 = pipeline.map(inputs, run_folder=tmp_path, **kw)
    assert isinstance(res1["whole"].output, PropagatedErrorSnapshot)

    failing["flag"] = False
    for out_names in (None, ["v"]):
        _assert_resume_rejected_unchanged(
            pipeline,
            inputs,
            tmp_path,
            r"'v'.*'whole'.*persisted results",
            resume_validations=("auto",),
            output_names=out_names,
            **kw,
        )


def test_safe_resume_empty_row_without_persisted_downstream(tmp_path: Path) -> None:
    """Empty-row partial slice leaves v unresolved with no downstream persisted; resume succeeds."""
    pipeline = Pipeline([_make_dynamic_v()])
    inputs = {"chunks": _ra([[], [20]])}
    kw = _map_kw("file_array", error_handling="continue")

    pipeline.map(inputs, run_folder=tmp_path, fixed_indices={"i": 0}, **kw)
    assert RunInfo.load(tmp_path).resolved_shapes["v"] == (1, "?")

    res2 = pipeline.map(inputs, run_folder=tmp_path, resume=True, fixed_indices={"i": 1}, **kw)
    assert (RunInfo.load(tmp_path).resolved_shapes["v"], res2["v"].output[1].tolist()) == (
        (1, 2),
        [[20, 40]],
    )
    assert pipeline.map(inputs, run_folder=tmp_path, resume=True, **kw)["v"].output.to_list() == [
        [],
        [[20, 40]],
    ]


@pytest.mark.parametrize("storage", _PERSIST_STORAGES)
def test_reject_resume_with_persisted_placeholder_downstream(tmp_path: Path, storage: str) -> None:
    """Reject resume when downstream persisted a successful result derived from placeholder shape."""
    pipeline = Pipeline([_make_dynamic_v(), _v_width])
    inputs = {"chunks": _ra([[], [10]])}
    kw = _map_kw(storage)

    # Empty row i=0 leaves v unresolved (1, "?") and persists width[0]=0 from placeholder
    res1 = pipeline.map(inputs, run_folder=tmp_path, fixed_indices={"i": 0}, **kw)
    assert (RunInfo.load(tmp_path).resolved_shapes["v"], res1["width"].output[0]) == ((1, "?"), 0)

    stale_match = r"'v'.*unresolved dynamic shape.*'width'.*persisted results"
    cases: list[tuple[str, dict[str, Any]]] = [
        (stale_match, {"fixed_indices": None}),
        (stale_match, {"fixed_indices": {"i": 1}}),
        ("`MapSpec`s do not match previous run", {"output_names": ["v"]}),
    ]
    for match, extra in cases:
        _assert_resume_rejected_unchanged(pipeline, inputs, tmp_path, match, **extra, **kw)

    res_fresh = pipeline.map(inputs, run_folder=tmp_path, resume=False, **kw)
    assert res_fresh["width"].output.tolist() == [2, 2]
    assert res_fresh["v"].output.to_list() == [[], [[10, 20]]]


def test_unrelated_omitted_branch_allows_subpipeline_resume(tmp_path: Path) -> None:
    """Unrelated non-mapped branches (error or normal) do not block resuming subpipeline `v`."""

    @pipefunc(output_name="other", bound={"t": 0})
    def fail_bound(t: int) -> int:
        msg = f"fail {t}"
        raise RuntimeError(msg)

    @pipefunc(output_name="other")
    def fail_default(t: int = 0) -> int:
        msg = f"fail {t}"
        raise RuntimeError(msg)

    @pipefunc(output_name="independent")
    def indep(other: int) -> int:
        return other + 1

    @pipefunc(output_name="normal_indep", bound={"s": 42})
    def ok_branch(s: int) -> int:
        return s + 1

    produce_v = _make_dynamic_v()
    pipe_bound = Pipeline([produce_v, fail_bound, indep, ok_branch])
    pipe_default = Pipeline([produce_v, fail_default, indep])
    inputs = {"chunks": _ra([[], [10]])}
    kw = _map_kw("file_array", error_handling="continue")

    for subdir, pipe, rv, explicit_sub in [
        ("auto", pipe_bound, "auto", False),
        ("skip", pipe_bound, "skip", False),
        ("explicit_subpipeline", pipe_bound, "auto", True),
        ("default_skip", pipe_default, "skip", False),
    ]:
        rf = tmp_path / subdir
        res1 = pipe.map(inputs, run_folder=rf, fixed_indices={"i": 0}, **kw)
        assert isinstance(res1["independent"].output, PropagatedErrorSnapshot)
        if pipe is pipe_bound:
            assert res1["normal_indep"].output == 43
        ri1 = RunInfo.load(rf)
        assert ri1.resolved_shapes["v"] == (1, "?")
        assert "v" not in ri1.ragged_dependents

        target = pipe.subpipeline(output_names={"v"}) if explicit_sub else pipe
        extra: dict[str, Any] = {} if explicit_sub else {"output_names": ["v"]}
        res2 = target.map(
            inputs,
            run_folder=rf,
            resume=True,
            resume_validation=rv,  # type: ignore[arg-type]
            fixed_indices={"i": 1},
            **kw,
            **extra,
        )
        assert (RunInfo.load(rf).resolved_shapes["v"], res2["v"].output[1].tolist()) == (
            (1, 2),
            [[10, 20]],
        )


def test_dependent_omitted_non_mapspec_branch_rejects_subpipeline_resume(tmp_path: Path) -> None:
    """Dependent non-mapped summary(v) rejects both output_names=['v'] and explicit subpipeline."""

    @pipefunc(output_name="summary")
    def summarize_whole(v: RaggedArray) -> int:
        last = v.shape[-1]
        assert isinstance(last, int)
        return last

    produce_v = _make_dynamic_v()
    pipeline = Pipeline([produce_v, summarize_whole])
    inputs = {"chunks": _ra([[], []])}
    kw = _map_kw("file_array")

    rf = tmp_path / "persisted"
    assert pipeline.map(inputs, run_folder=rf, **kw)["summary"].output == 0
    ri1 = RunInfo.load(rf)
    assert (ri1.resolved_shapes["v"], ri1.ragged_dependents["v"]) == ((0, "?"), ("summary",))

    match = r"'v'.*unresolved dynamic shape.*'summary'.*persisted results"
    _assert_subpipeline_resume_rejected(pipeline, inputs, rf, ["v"], match, **kw)

    # Chained subpipeline resume preserves ragged_dependents even when summary never persisted yet
    @pipefunc(output_name="summary")
    def abort_summary(v: RaggedArray) -> int:
        msg = "aborted before persisting summary"
        raise RuntimeError(msg)

    pipe_abort = Pipeline([produce_v, abort_summary])
    rf_chain = tmp_path / "chained"
    with pytest.raises(RuntimeError, match="aborted before persisting summary"):
        pipe_abort.map(inputs, run_folder=rf_chain, **kw)
    assert RunInfo.load(rf_chain).ragged_dependents["v"] == ("summary",)

    pipe_abort.map(inputs, run_folder=rf_chain, output_names=["v"], resume=True, **kw)
    assert RunInfo.load(rf_chain).ragged_dependents["v"] == ("summary",)


@pytest.mark.parametrize("storage", _PERSIST_STORAGES)
def test_multi_output_sibling_consumer_scoping_on_resume(tmp_path: Path, storage: str) -> None:
    """On multi-output (v, b), a consumer of only `b` is not treated as a dependent of `v`."""

    consume_b = pipefunc(output_name="c", mapspec="b[i, :, :] -> c[i]")(lambda b: int(b.shape[0]))
    double_c = pipefunc(output_name="c_twice", mapspec="c[i] -> c_twice[i]")(lambda c: c * 2)

    make_vb = _make_vb_func()
    pipeline = Pipeline([make_vb, consume_b, double_c])
    inputs = {"chunks": _ra([[], [10]])}
    kw = _map_kw(storage, internal_shapes={"v": "?", "b": 2})

    rf = tmp_path / "sibling_only"
    res1 = pipeline.map(inputs, run_folder=rf, fixed_indices={"i": 0}, **kw)
    assert (res1["c"].output[0], res1["c_twice"].output[0]) == (0, 0)
    ri1 = RunInfo.load(rf)
    assert (ri1.resolved_shapes["v"], ri1.resolved_shapes["b"]) == ((1, "?"), (1, 2))
    assert "v" not in ri1.ragged_dependents
    assert ri1.ragged_dependents["b"] == ("c", "c_twice")

    res2 = pipeline.map(inputs, run_folder=rf, resume=True, fixed_indices={"i": 1}, **kw)
    assert RunInfo.load(rf).resolved_shapes["v"] == (1, 2)
    assert (res2["v"].output[1].tolist(), res2["b"].output[1].tolist()) == ([[10, 20]], [[11, 12]])
    assert (res2["c"].output[1], res2["c_twice"].output[1]) == (1, 2)

    # Consumer `d` of BOTH (v, b) IS recorded under ragged_dependents["v"] and rejects resume
    consume_both = pipefunc(output_name="d", mapspec="v[i, :, :], b[i, :, :] -> d[i]")(
        lambda v, b: int(v.shape[-1]) + int(b.shape[0]),
    )

    pipe_both = Pipeline([make_vb, consume_b, consume_both])
    rf_both = tmp_path / "both"
    pipe_both.map(inputs, run_folder=rf_both, fixed_indices={"i": 0}, **kw)
    ri_both = RunInfo.load(rf_both)
    assert (ri_both.ragged_dependents["v"], ri_both.ragged_dependents["b"]) == (("d",), ("c", "d"))
    with pytest.raises(ValueError, match=r"'v'.*unresolved dynamic shape.*'d'.*persisted results"):
        pipe_both.map(inputs, run_folder=rf_both, resume=True, **kw)


@pytest.mark.parametrize("storage", _PERSIST_STORAGES)
@pytest.mark.parametrize("scheduling_strategy", ["generation", "eager"])
def test_reject_resume_unresolved_sibling_with_persisted_downstream(
    tmp_path: Path,
    storage: str,
    scheduling_strategy: str,
) -> None:
    """Reject resume when unresolved `v` would overwrite persisted sibling `b` with stale `c`."""
    failing = {"flag": True}

    consume_b = pipefunc(output_name="c", mapspec="b[i, j*, :] -> c[i, j*]")(
        lambda b: int(np.sum(b)),
    )

    pipeline = Pipeline([_make_vb_func(failing), consume_b])
    inputs = {"chunks": _ra(_CHUNKS_10_20)}
    kw = _map_kw(
        storage,
        internal_shapes={"v": "?", "b": 2},
        error_handling="continue",
        scheduling_strategy=scheduling_strategy,
    )

    res1 = pipeline.map(inputs, run_folder=tmp_path, **kw)
    ri1 = RunInfo.load(tmp_path)
    assert (ri1.resolved_shapes["v"], ri1.resolved_shapes["b"]) == ((2, "?"), (2, 2))
    assert all(isinstance(x, ErrorSnapshot) for i in range(2) for x in res1["b"].output[i, 0])
    assert all(isinstance(res1["c"].output[i, 0], PropagatedErrorSnapshot) for i in range(2))

    failing["flag"] = False
    sib_match = r"'v'.*unresolved dynamic shape.*co-produced sibling 'b'.*'c'.*persisted results"
    _assert_resume_rejected_unchanged(pipeline, inputs, tmp_path, sib_match, **kw)
    _assert_subpipeline_resume_rejected(
        pipeline,
        inputs,
        tmp_path,
        ["v", "b"],
        "`MapSpec`s do not match previous run",
        **kw,
    )

    res_fresh = pipeline.map(inputs, run_folder=tmp_path, resume=False, **kw)
    assert RunInfo.load(tmp_path).resolved_shapes["v"] == (2, 2)
    assert (
        res_fresh["c"].output.to_list(),
        res_fresh["b"].output.to_list(),
        res_fresh["v"].output.to_list(),
    ) == ([[23], [43]], [[[11, 12]], [[21, 22]]], [[[10, 20]], [[20, 40]]])


def test_non_mapspec_sibling_consumer_and_mixed_producer_tracked_dependents(tmp_path: Path) -> None:
    """Subpipeline resume rejects persisted non-mapspec consumer of sibling `b` via ragged_dependents."""
    failing = {"flag": True}

    consume_b_whole = pipefunc(output_name="c_whole")(
        lambda b: int(sum(int(np.sum(row)) for row in b.to_list())),
    )

    pipeline = Pipeline([_make_vb_func(failing), consume_b_whole])
    inputs = {"chunks": _ra(_CHUNKS_10_20)}
    kw = _map_kw("file_array", internal_shapes={"v": "?", "b": 2}, error_handling="continue")
    rf = tmp_path / "non_mapspec"

    res1 = pipeline.map(inputs, run_folder=rf, **kw)
    assert isinstance(res1["c_whole"].output, PropagatedErrorSnapshot)
    ri1 = RunInfo.load(rf)
    assert (ri1.resolved_shapes["v"], ri1.ragged_dependents["b"]) == ((2, "?"), ("c_whole",))

    failing["flag"] = False
    match = r"'v'.*unresolved dynamic shape.*co-produced sibling 'b'.*'c_whole'.*persisted results"
    _assert_subpipeline_resume_rejected(pipeline, inputs, rf, ["v", "b"], match, **kw)

    # Mixed ragged+regular producer tracks regular sibling dependents in ragged_dependents
    split_and_tag = pipefunc(output_name=("rows", "reg"), mapspec="x[i] -> rows[i, j*], reg[i]")(
        lambda x: ([x, x + 1], x * 10),
    )
    sum_reg = pipefunc(output_name="reg_sum")(lambda reg: int(np.sum(reg)))

    rf_mixed = tmp_path / "mixed"
    _map(Pipeline([split_and_tag, sum_reg]), {"x": [1, 2]}, rf_mixed)
    assert RunInfo.load(rf_mixed).ragged_dependents["reg"] == ("reg_sum",)


@pytest.mark.parametrize("storage", _PERSIST_STORAGES)
def test_single_step_multi_output_recovery_without_consumer_succeeds(
    tmp_path: Path,
    storage: str,
) -> None:
    """With no consumer of `b`, resuming after all-error Run 1 recovers both `v` and `b`."""
    failing = {"flag": True}
    pipeline = Pipeline([_make_vb_func(failing)])
    inputs = {"chunks": _ra(_CHUNKS_10_20)}
    kw = _map_kw(storage, internal_shapes={"v": "?", "b": 2}, error_handling="continue")

    res1 = pipeline.map(inputs, run_folder=tmp_path, **kw)
    assert RunInfo.load(tmp_path).resolved_shapes["v"] == (2, "?")
    assert all(isinstance(x, ErrorSnapshot) for i in range(2) for x in res1["b"].output[i, 0])

    failing["flag"] = False
    res2 = pipeline.map(inputs, run_folder=tmp_path, resume=True, **kw)
    assert RunInfo.load(tmp_path).resolved_shapes["v"] == (2, 2)
    expected_vb = ([[[10, 20]], [[20, 40]]], [[[11, 12]], [[21, 22]]])
    assert (res2["v"].output.to_list(), res2["b"].output.to_list()) == expected_vb
    loaded_v, loaded_b = load_outputs("v", "b", run_folder=tmp_path)
    assert (loaded_v.to_list(), loaded_b.to_list()) == expected_vb


def test_resume_unchanged_and_modified_slurm_spilled_ragged_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default resume succeeds on unchanged auto-spilled Slurm RaggedArray and rejects changes."""
    from pipefunc.helpers import FileValue
    from pipefunc.map import _run_info as run_info_mod

    calls = [0]

    @pipefunc(output_name="out", mapspec="chunks[i, j*] -> out[i, j*]", resources_scope="element")
    def inc_chunk(chunks: int) -> int:
        calls[0] += 1
        return chunks + 1

    pipeline = Pipeline([inc_chunk])
    monkeypatch.setattr(run_info_mod, "_MAX_SIZE_BYTES_INPUT", 1)
    monkeypatch.setattr(run_info_mod, "_input_used_in_slurm_executor", lambda *_args: True)

    ra = RaggedArray.from_lists([[1, 2], [], [3, 4, 5]])
    with pytest.warns(UserWarning, match="too large"):
        res1 = pipeline.map(
            {"chunks": ra},
            run_folder=tmp_path,
            parallel=False,
            storage="file_array",
        )
    assert calls[0] == 5
    assert res1["out"].output.to_list() == [[2, 3], [], [4, 5, 6]]
    assert isinstance(RunInfo.load(tmp_path).inputs["chunks"], FileValue)

    # Run 2: unchanged RaggedArray with default resume_validation="auto" succeeds and reuses outputs
    calls[0] = 0
    with pytest.warns(UserWarning, match="too large"):
        res2 = pipeline.map(
            {"chunks": RaggedArray.from_lists([[1, 2], [], [3, 4, 5]])},
            run_folder=tmp_path,
            resume=True,
            parallel=False,
            storage="file_array",
        )
    assert calls[0] == 0
    assert res2["out"].output.to_list() == [[2, 3], [], [4, 5, 6]]
    assert isinstance(RunInfo.load(tmp_path).inputs["chunks"], FileValue)

    # Run 3: modified RaggedArray (same layout, different element) fails resume validation
    modified = RaggedArray.from_lists([[1, 99], [], [3, 4, 5]])
    with pytest.raises(ValueError, match="do not match previous run"):
        pipeline.map(
            {"chunks": modified},
            run_folder=tmp_path,
            resume=True,
            parallel=False,
            storage="file_array",
        )


def test_zarr_file_array_has_index_unresolved(tmp_path: Path) -> None:
    """ZarrFileArray.has_index returns False while internal_shape is unresolved."""
    pytest.importorskip("zarr")
    from pipefunc.map._storage_array._zarr import ZarrFileArray

    arr = ZarrFileArray(
        tmp_path / "unresolved.zarr",
        shape=(2,),
        internal_shape=("?",),
        shape_mask=(True, False),
    )
    assert arr.has_index(0) is False


def test_run_info_ragged_meta_empty_and_dynamic_shape_propagation(tmp_path: Path) -> None:
    """Plain RunInfo has empty ragged_meta; dynamic 2-D output propagates downstream ragged shapes."""
    from pipefunc.map._run_info import _ragged_output_dependents

    plain_dir = tmp_path / "plain"
    plain_pipe = Pipeline([pipefunc(output_name="y", mapspec="x[i] -> y[i]")(lambda x: x + 1)])
    plain_pipe.map({"x": [1, 2]}, run_folder=plain_dir, parallel=False)
    assert RunInfo.load(plain_dir).ragged_meta == {}
    assert _ragged_output_dependents(plain_pipe, "nonexistent") == ()

    # Non-mapspec 2-D output with internal_shape=("?",) feeding regular + ragged consumers
    @pipefunc(output_name="base", internal_shape=("?",))
    def make_base(n: int) -> np.ndarray:
        return np.arange(n * 3).reshape(n, 3)

    @pipefunc(output_name="reg", mapspec="base[i] -> reg[i]")
    def sum_row(base: np.ndarray) -> int:
        return int(np.sum(base))

    @pipefunc(output_name="chunks", mapspec="base[i] -> chunks[i, j*]")
    def split_row(base: np.ndarray) -> list[int]:
        return [int(v) for v in base[:2]]

    dyn_dir = tmp_path / "dyn"
    dyn_pipe = Pipeline([make_base, sum_row, split_row])
    res = dyn_pipe.map({"n": 2}, run_folder=dyn_dir, parallel=False, storage="file_array")
    assert res["reg"].output.tolist() == [3, 12]
    assert res["chunks"].output.to_list() == [[0, 1], [3, 4]]


def test_validate_resume_ragged_layout_errors() -> None:
    """Direct validation checks for root and persisted resume ragged layouts."""
    from pipefunc.map._mapspec import RaggedArrayMeta
    from pipefunc.map._ragged import RaggedLayout
    from pipefunc.map._run_info import (
        _validate_persisted_resume_layout,
        _validate_root_resume_layout,
    )

    base = RaggedLayout.from_lengths(("i",), (2,), "j", [1, 2])
    root_cases = [
        ({}, "missing from previous run"),
        ({"chunks": RaggedLayout.from_lengths(("k",), (2,), "j", [1, 2])}, "parent_axes"),
        ({"chunks": RaggedLayout.from_lengths(("i",), (3,), "j", [1, 1, 1])}, "parent_shape"),
        ({"chunks": RaggedLayout.from_lengths(("i",), (2,), "m", [1, 2])}, "Ragged axis"),
        ({"chunks": RaggedLayout.from_lengths(("i",), (2,), "j", [2, 1])}, "offsets"),
    ]
    for old_layouts, match in root_cases:
        with pytest.raises(ValueError, match=match):
            _validate_root_resume_layout("chunks", base, old_layouts)

    meta = RaggedArrayMeta("chunks", ("i",), "j", (), (), ("i", "j"))
    persisted_cases: list[tuple[RaggedLayout, dict[str, RaggedArrayMeta], dict[str, Any], str]] = [
        (base, {}, {}, "Unexpected ragged layout"),
        (
            RaggedLayout.from_lengths(("k",), (2,), "j", [1, 2]),
            {"chunks": meta},
            {},
            "parent_axes",
        ),
        (
            RaggedLayout.from_lengths(("i",), (2,), "m", [1, 2]),
            {"chunks": meta},
            {},
            "Ragged axis",
        ),
        (base, {"chunks": meta}, {"chunks": (3, "?")}, "parent_shape"),
    ]
    for old_layout, rmeta, lshapes, match in persisted_cases:
        with pytest.raises(ValueError, match=match):
            _validate_persisted_resume_layout("chunks", old_layout, rmeta, lshapes)

    # Missing logical_shape entry is a clean no-op
    _validate_persisted_resume_layout("chunks", base, {"chunks": meta}, {})


def test_resume_mixed_producer_complete_and_staged_error_parent(tmp_path: Path) -> None:
    """Resuming a completed mixed producer (with/without results) and a staged error parent."""
    # 1. Completed mixed producer resumed with return_results=True and return_results=False
    mixed_dir = tmp_path / "mixed"
    calls = [0]

    @pipefunc(output_name=("chunks", "count"), mapspec="x[i] -> chunks[i, j*], count[i]")
    def split_and_count(x: int) -> tuple[list[int], int]:
        calls[0] += 1
        return list(range(x)), x

    mixed_pipe = Pipeline([split_and_count])
    res1 = mixed_pipe.map({"x": [1, 3]}, run_folder=mixed_dir, parallel=False, storage="file_array")
    assert calls[0] == 2
    assert res1["chunks"].output.to_list() == [[0], [0, 1, 2]]
    assert res1["count"].output.tolist() == [1, 3]

    calls[0] = 0
    res2 = mixed_pipe.map(
        {"x": [1, 3]},
        run_folder=mixed_dir,
        resume=True,
        parallel=False,
        storage="file_array",
        return_results=True,
    )
    assert calls[0] == 0
    assert res2["chunks"].output.to_list() == [[0], [0, 1, 2]]
    assert res2["count"].output.tolist() == [1, 3]

    res3 = mixed_pipe.map(
        {"x": [1, 3]},
        run_folder=mixed_dir,
        resume=True,
        parallel=False,
        storage="file_array",
        return_results=False,
    )
    assert calls[0] == 0
    assert res3 == {}

    # 2. Staged error parent in args.existing on producer resume
    staged_dir = tmp_path / "staged_err"
    abort_second = [True]

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def fail_then_abort(x: int) -> list[int]:
        if x == 0:
            msg = "parent 0 error"
            raise ValueError(msg)
        if abort_second[0]:
            raise KeyboardInterrupt
        return [x, x + 1]

    err_pipe = Pipeline([fail_then_abort])
    with pytest.raises(KeyboardInterrupt):
        err_pipe.map(
            {"x": [0, 1]},
            run_folder=staged_dir,
            parallel=False,
            storage="file_array",
            error_handling="continue",
            return_results=False,
        )

    abort_second[0] = False
    res_err = err_pipe.map(
        {"x": [0, 1]},
        run_folder=staged_dir,
        resume=True,
        parallel=False,
        storage="file_array",
        error_handling="continue",
        return_results=False,
    )
    assert res_err == {}
    ra = load_outputs("chunks", run_folder=staged_dir)
    assert ra.layout.error_parents == (0,)
    assert isinstance(ra.flat_data[0], ErrorSnapshot)
    assert ra[1].tolist() == [1, 2]


def test_resume_producer_parent_shape_mismatch_and_consumer_existing_shape_recovery(
    tmp_path: Path,
) -> None:
    """Recomputed producer rejects changed parent_shape; consumer resolves '?' from existing."""
    # 1. Producer parent_shape mismatch when recomputing dynamic non-mapspec input
    mismatch_dir = tmp_path / "mismatch"

    @pipefunc(output_name="xs", internal_shape=("?",))
    def make_xs(n: int) -> list[int]:
        return list(range(1, n + 1))

    @pipefunc(output_name="chunks", mapspec="xs[i] -> chunks[i, j*]")
    def expand(xs: int) -> list[int]:
        return [xs]

    @pipefunc(output_name="out", mapspec="chunks[i, j*] -> out[i, j*]")
    def inc(chunks: int) -> int:
        return chunks + 1

    pipe1 = Pipeline([make_xs, expand, inc])
    storage_cfg: dict[str | tuple[str, ...], str] = {
        "xs": "dict",
        "chunks": "dict",
        "out": "file_array",
    }
    pipe1.map({"n": 2}, run_folder=mismatch_dir, parallel=False, storage=storage_cfg)
    (mismatch_dir / "outputs" / "xs.cloudpickle").unlink()
    with pytest.raises(ValueError, match="does not match persisted parent shape"):
        pipe1.map(
            {"n": 3},
            run_folder=mismatch_dir,
            resume=True,
            resume_validation="skip",
            parallel=False,
            storage=storage_cfg,
        )

    # 2. Consumer crash-recovery resolves internal_shape='?' from args.existing when missing fails
    rec_dir = tmp_path / "recover"
    crash_first = [True]

    @pipefunc(output_name="out", mapspec="chunks[i, j*] -> out[i, j*, p]", internal_shape="?")
    def dyn_consume(chunks: int) -> np.ndarray:
        if chunks == 2:
            if crash_first[0]:
                raise KeyboardInterrupt
            msg = "fail on 2"
            raise ValueError(msg)
        return np.array([chunks, chunks + 10])

    pipe2 = Pipeline([dyn_consume])
    ra_in = _ra([[1, 2]])
    with pytest.raises(KeyboardInterrupt):
        pipe2.map(
            {"chunks": ra_in},
            run_folder=rec_dir,
            parallel=False,
            storage="file_array",
            error_handling="continue",
        )
    crash_first[0] = False
    res_rec = pipe2.map(
        {"chunks": ra_in},
        run_folder=rec_dir,
        resume=True,
        parallel=False,
        storage="file_array",
        error_handling="continue",
    )
    out_ra = res_rec["out"].output
    assert out_ra.flat_data.shape == (2, 2)
    assert out_ra.flat_data[0].tolist() == [1, 11]
    assert isinstance(out_ra.flat_data[1, 0], ErrorSnapshot)
