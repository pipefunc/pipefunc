"""Tests for Ragged Arrays v1: continue error handling, resume, persistence, and partial loads."""

from __future__ import annotations

import contextlib
import shutil
import warnings
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
import pytest

from pipefunc import Pipeline, pipefunc
from pipefunc._utils import is_equal
from pipefunc.exceptions import ErrorSnapshot, PropagatedErrorSnapshot
from pipefunc.map import RaggedArray, load_all_outputs, load_outputs
from pipefunc.map._ragged import RaggedLayout
from pipefunc.map._run_info import RunInfo

if TYPE_CHECKING:
    from concurrent.futures import Executor
    from contextlib import AbstractContextManager
    from pathlib import Path


# ---------------------------------------------------------------------------
# Module-level picklable PipeFuncs (for ProcessPoolExecutor tests)
# ---------------------------------------------------------------------------


@pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
def _split_maybe_fail(x: int) -> list[int]:
    if x < 0:
        msg = "bad parent"
        raise ValueError(msg)
    return [10 * x + k for k in range(x)]


@pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
def _embed_maybe_fail(chunks: int) -> float:
    if chunks == 31:
        msg = "bad element"
        raise ValueError(msg)
    return chunks + 0.5


@pipefunc(output_name="s", mapspec="emb[i, :] -> s[i]")
def _sum_row(emb: np.ndarray) -> float:
    return float(sum(emb))


@pipefunc(output_name="s_prod", mapspec="chunks[i, :] -> s_prod[i]")
def _sum_prod_row(chunks: np.ndarray) -> int:
    return int(sum(chunks))


@pipefunc(output_name="whole_emb")
def _whole_emb(emb: RaggedArray) -> int:
    return emb.size


@pipefunc(output_name="rows", mapspec="x[i] -> rows[i, j*]")
def _rows_producer(x: int) -> list[int]:
    return list(range(x))


@pipefunc(output_name="rows", mapspec="x[i] -> rows[i, j*]")
def _rows_must_not_run(x: int) -> list[int]:
    msg = f"producer should not recompute for x={x}"
    raise AssertionError(msg)


@pipefunc(output_name="a", mapspec="x[i] -> a[i]")
def _always_fail_a(x: int) -> int:
    msg = f"sibling boom {x}"
    raise ValueError(msg)


@pipefunc(output_name="a", mapspec="x[i] -> a[i]")
def _fixed_a(x: int) -> int:
    return x + 10


@pipefunc(output_name="whole_chunks")
def _whole_chunks(chunks: RaggedArray) -> int:
    return chunks.size


@pipefunc(output_name="c", mapspec="x[i] -> c[i, j*]")
def _split_by_len(x: int) -> list[int]:
    return [10 * x + k for k in range(x)]


@pipefunc(output_name="e", mapspec="c[i, j*] -> e[i, j*]")
def _double_cell(c: int) -> int:
    return c * 2


@pipefunc(output_name="x", mapspec="... -> x[i]", internal_shape="?")
def _gen_dyn(n: int) -> list[int]:
    return [i + 1 for i in range(n)]


@pipefunc(output_name="c", mapspec="x[i] -> c[i, j*]")
def _split_range(x: int) -> list[int]:
    return list(range(x))


@pipefunc(output_name="d", mapspec="c[i, j*] -> d[i, j*]")
def _inc10(c: int) -> int:
    return c + 10


# ===========================================================================
# 1. error_handling="continue" tests
# ===========================================================================


@pytest.mark.parametrize("storage", ["dict", "file_array"])
def test_continue_failed_parent_and_failed_element_propagation(
    storage: str,
    tmp_path: Path,
) -> None:
    p = Pipeline(
        [_split_maybe_fail, _embed_maybe_fail, _sum_row, _sum_prod_row, _whole_emb, _whole_chunks],
    )
    res = p.map(
        {"x": [2, -1, 3]},
        run_folder=tmp_path / storage,
        parallel=False,
        storage=storage,
        error_handling="continue",
    )

    chunks = res["chunks"].output
    assert isinstance(chunks, RaggedArray)
    assert chunks.lengths.tolist() == [2, 1, 3]
    assert chunks[0].tolist() == [20, 21]
    assert isinstance(chunks[1][0], ErrorSnapshot)
    assert chunks[2].tolist() == [30, 31, 32]

    emb = res["emb"].output
    assert isinstance(emb, RaggedArray)
    assert emb[0].tolist() == [20.5, 21.5]
    assert isinstance(emb[1][0], PropagatedErrorSnapshot)
    assert emb[2][0] == 30.5
    assert isinstance(emb[2][1], ErrorSnapshot)
    assert emb[2][2] == 32.5

    # Reducers propagate errors per parent without failing healthy parents
    assert res["s"].output[0] == 42.0
    assert isinstance(res["s"].output[1], PropagatedErrorSnapshot)
    assert isinstance(res["s"].output[2], PropagatedErrorSnapshot)

    assert res["s_prod"].output[0] == 41
    assert isinstance(res["s_prod"].output[1], PropagatedErrorSnapshot)
    assert res["s_prod"].output[2] == 93

    # Whole-array consumers are skipped with PropagatedErrorSnapshot
    assert isinstance(res["whole_emb"].output, PropagatedErrorSnapshot)
    assert isinstance(res["whole_chunks"].output, PropagatedErrorSnapshot)


def test_continue_whole_array_runs_when_no_errors() -> None:
    @pipefunc(output_name="c", mapspec="x[i] -> c[i, j*]")
    def _typed_split(x: int) -> np.ndarray:
        return np.arange(x, dtype=np.int64)

    @pipefunc(output_name="w")
    def _whole(c: RaggedArray) -> int:
        return c.size

    res = Pipeline([_typed_split, _whole]).map(
        {"x": [2, 0, 3]},
        parallel=False,
        storage="dict",
        error_handling="continue",
    )
    assert res["w"].output == 5


def test_continue_with_process_pool_return_results_false_and_slurm_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = Pipeline([_split_maybe_fail, _embed_maybe_fail, _sum_row])
    rf = tmp_path / "pool"
    with ProcessPoolExecutor(max_workers=2) as ex:
        res = p.map(
            {"x": [2, -1, 3]},
            run_folder=rf,
            executor=ex,
            return_results=False,
            storage="file_array",
            error_handling="continue",
        )
    assert res == {}
    loaded_chunks, loaded_emb, loaded_s = load_outputs("chunks", "emb", "s", run_folder=rf)
    assert isinstance(loaded_chunks[1][0], ErrorSnapshot)
    assert isinstance(loaded_emb[1][0], PropagatedErrorSnapshot)
    assert isinstance(loaded_emb[2][1], ErrorSnapshot)
    assert loaded_s[0] == 42.0
    assert isinstance(loaded_s[1], PropagatedErrorSnapshot)
    assert isinstance(loaded_s[2], PropagatedErrorSnapshot)

    # Slurm-style local routing (should_filter_error_indices=True) with continue
    from pipefunc.map import _run

    split_calls: list[tuple[list[int], list[int]]] = []
    orig_split = _run._split_error_and_valid_indices

    def _spy_split(proc: Any, indices: list[int]) -> tuple[list[int], list[int]]:
        result = orig_split(proc, indices)
        split_calls.append(result)
        return result

    monkeypatch.setattr("pipefunc.map._run.is_slurm_executor", lambda _ex: True)
    monkeypatch.setattr(
        "pipefunc.map._run.should_filter_error_indices",
        lambda _ex, eh: eh == "continue",
    )
    monkeypatch.setattr("pipefunc.map._run._split_error_and_valid_indices", _spy_split)
    with ThreadPoolExecutor(max_workers=2) as thread_ex:
        r_slurm = p.map(
            {"x": [2, -1, 3]},
            run_folder=tmp_path / "slurm_err",
            executor=thread_ex,
            storage="file_array",
            error_handling="continue",
        )
    assert any(err_idx for err_idx, _ in split_calls)
    assert r_slurm["s"].output[0] == 42.0
    assert isinstance(r_slurm["s"].output[1], PropagatedErrorSnapshot)
    assert isinstance(r_slurm["s"].output[2], PropagatedErrorSnapshot)


# ===========================================================================
# 2. Resume, layout validation, and persistence tests
# ===========================================================================


def test_full_and_partial_resume_and_layout_mismatch(tmp_path: Path) -> None:
    calls = {"split": 0, "embed": 0, "sum": 0}

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def _s(x: int) -> list[int]:
        calls["split"] += 1
        return [10 * x + k for k in range(x)]

    @pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
    def _e(chunks: int) -> float:
        calls["embed"] += 1
        return chunks + 0.5

    @pipefunc(output_name="s", mapspec="emb[i, :] -> s[i]")
    def _r(emb: np.ndarray) -> float:
        calls["sum"] += 1
        return float(sum(emb))

    p = Pipeline([_s, _e, _r])
    rf = tmp_path / "run"

    # Initial run
    r1 = p.map({"x": [2, 0, 3]}, run_folder=rf, parallel=False, storage="file_array")
    assert calls == {"split": 3, "embed": 5, "sum": 3}
    assert (rf / "ragged_layouts" / "chunks.npz").is_file()

    # Full resume: 0 recomputations
    r2 = p.map({"x": [2, 0, 3]}, run_folder=rf, parallel=False, storage="file_array", resume=True)
    assert calls == {"split": 3, "embed": 5, "sum": 3}
    assert r2["emb"].output == r1["emb"].output
    assert r2["s"].output.tolist() == r1["s"].output.tolist()

    # Partial consumer resume: delete 2 consumer cells -> only 2 recomputed
    emb_files = sorted((rf / "outputs" / "emb").glob("*.pickle"))
    assert len(emb_files) == 5
    emb_files[0].unlink()
    emb_files[3].unlink()
    r3 = p.map({"x": [2, 0, 3]}, run_folder=rf, parallel=False, storage="file_array", resume=True)
    assert calls == {"split": 3, "embed": 7, "sum": 3}
    assert r3["emb"].output == r1["emb"].output

    # Partial producer resume with SAME layout: delete 1 producer row -> 1 recomputed
    chunk_files = sorted((rf / "outputs" / "chunks").glob("*.pickle"))
    chunk_files[0].unlink()
    r4 = p.map({"x": [2, 0, 3]}, run_folder=rf, parallel=False, storage="file_array", resume=True)
    assert calls == {"split": 4, "embed": 7, "sum": 3}
    assert r4["chunks"].output == r1["chunks"].output

    # Resume with CHANGED producer layout -> ValueError ("use `resume=False`")
    shutil.rmtree(rf / "outputs" / "chunks")
    with pytest.raises(ValueError, match="use a new `run_folder` or `resume=False`"):
        p.map(
            {"x": [1, 0, 3]},
            run_folder=rf,
            parallel=False,
            storage="file_array",
            resume=True,
            resume_validation="skip",
        )


def test_resume_root_ragged_inputs_and_dynamic_parent(tmp_path: Path) -> None:
    calls = 0

    @pipefunc(output_name="emb", mapspec="docs[i, j*] -> emb[i, j*]")
    def _rc(docs: int) -> int:
        nonlocal calls
        calls += 1
        return docs * 2

    @pipefunc(output_name="s", mapspec="emb[i, :] -> s[i]")
    def _tot(emb: np.ndarray) -> int:
        return int(sum(emb))

    p = Pipeline([_rc, _tot])
    rf = tmp_path / "root"
    docs = [[1, 2], [], [3, 4, 5]]
    p.map({"docs": docs}, run_folder=rf, parallel=False, storage="file_array")
    assert calls == 5

    # Resuming with identical root ragged input produces no warnings and 0 new calls
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = p.map({"docs": docs}, run_folder=rf, parallel=False, storage="file_array", resume=True)
    assert calls == 5
    assert r["emb"].output.to_list() == [[2, 4], [], [6, 8, 10]]

    # Changed root ragged input (different layout or different values) raises ValueError
    with pytest.raises(ValueError, match="Shapes do not match|do not match previous run"):
        p.map(
            {"docs": [[1, 2, 9], [], [3, 4, 5]]},
            run_folder=rf,
            parallel=False,
            storage="file_array",
            resume=True,
        )
    with pytest.raises(ValueError, match="do not match previous run"):
        p.map(
            {"docs": [[1, 99], [], [3, 4, 5]]},
            run_folder=rf,
            parallel=False,
            storage="file_array",
            resume=True,
        )

    # Dynamic regular parent axis upstream + resume
    @pipefunc(output_name="x", mapspec="... -> x[i]", internal_shape="?")
    def _gen(n: int) -> list[int]:
        return list(range(n))

    @pipefunc(output_name="c", mapspec="x[i] -> c[i, j*]")
    def _sp(x: int) -> list[int]:
        return [x] * x

    @pipefunc(output_name="e", mapspec="c[i, j*] -> e[i, j*]")
    def _inc(c: int) -> int:
        return c + 1

    p_dyn = Pipeline([_gen, _sp, _inc])
    rf_dyn = tmp_path / "dyn"
    r1 = p_dyn.map({"n": 3}, run_folder=rf_dyn, parallel=False, storage="file_array")
    r2 = p_dyn.map({"n": 3}, run_folder=rf_dyn, parallel=False, storage="file_array", resume=True)
    assert r2["e"].output == r1["e"].output


def test_resume_continue_errors_stay_errors(tmp_path: Path) -> None:
    p = Pipeline([_split_maybe_fail, _embed_maybe_fail, _sum_row])
    rf = tmp_path / "cont_resume"
    r1 = p.map(
        {"x": [2, -1, 3]},
        run_folder=rf,
        parallel=False,
        storage="file_array",
        error_handling="continue",
    )
    r2 = p.map(
        {"x": [2, -1, 3]},
        run_folder=rf,
        parallel=False,
        storage="file_array",
        error_handling="continue",
        resume=True,
    )
    assert isinstance(r1["chunks"].output[1][0], ErrorSnapshot)
    assert isinstance(r2["chunks"].output[1][0], ErrorSnapshot)
    assert isinstance(r2["emb"].output[2][1], ErrorSnapshot)
    assert isinstance(r2["s"].output[1], PropagatedErrorSnapshot)


def test_load_outputs_incomplete_run_raises_value_error(tmp_path: Path) -> None:
    p = Pipeline([_split_maybe_fail, _embed_maybe_fail, _sum_row])
    rf = tmp_path / "incomplete"
    res = p.map({"x": [2, 0, 2]}, run_folder=rf, parallel=False, storage="file_array")

    # 1. Missing consumer cell -> ValueError ("missing cells")
    emb_file = next((rf / "outputs" / "emb").glob("*.pickle"))
    backup = emb_file.read_bytes()
    emb_file.unlink()
    with pytest.raises(ValueError, match="missing cells"):
        load_outputs("emb", run_folder=rf)
    with pytest.raises(ValueError, match="missing cells"):
        load_all_outputs(rf)
    emb_file.write_bytes(backup)

    # 2. Missing producer cell -> ValueError ("missing cells")
    chunk_file = next((rf / "outputs" / "chunks").glob("*.pickle"))
    chunk_backup = chunk_file.read_bytes()
    chunk_file.unlink()
    with pytest.raises(ValueError, match="missing cells"):
        load_outputs("chunks", run_folder=rf)
    chunk_file.write_bytes(chunk_backup)

    # 3. Missing layout file -> consumer fails, producer with all rows on disk still loads cleanly
    (rf / "ragged_layouts" / "chunks.npz").unlink()
    assert load_outputs("chunks", run_folder=rf) == res["chunks"].output
    with pytest.raises(ValueError, match="incomplete run"):
        load_outputs("emb", run_folder=rf)

    # RunInfo.load still succeeds cleanly without ragged_layouts dir
    shutil.rmtree(rf / "ragged_layouts")
    ri = RunInfo.load(rf)
    assert ri.ragged_layouts == {}


def test_resume_skip_rejects_changed_root_layout_with_same_total(tmp_path: Path) -> None:
    @pipefunc(output_name="out", mapspec="docs[i, j*] -> out[i, j*]")
    def _inc(docs: int) -> int:
        return docs + 1

    p = Pipeline([_inc])
    rf = tmp_path / "root_skip"
    p.map({"docs": [[10], [20, 30]]}, run_folder=rf, parallel=False, storage="file_array")

    # Same total length (3), different offsets ([0, 1, 3] vs [0, 2, 3]) must fail even with skip
    with pytest.raises(ValueError, match="Ragged layout for `docs` does not match"):
        p.map(
            {"docs": [[10, 20], [30]]},
            run_folder=rf,
            parallel=False,
            storage="file_array",
            resume=True,
            resume_validation="skip",
        )


def test_resume_strict_with_string_ndarray_root(tmp_path: Path) -> None:
    calls = 0

    @pipefunc(output_name="out", mapspec="docs[i, j*] -> out[i, j*]")
    def _strlen(docs: str) -> int:
        nonlocal calls
        calls += 1
        return len(docs)

    p = Pipeline([_strlen])
    rf = tmp_path / "str_root"
    docs = [np.array(["a", "bb"]), np.array(["ccc"])]
    r1 = p.map({"docs": docs}, run_folder=rf, parallel=False, storage="file_array")
    assert calls == 3
    r2 = p.map(
        {"docs": docs},
        run_folder=rf,
        parallel=False,
        storage="file_array",
        resume=True,
        resume_validation="strict",
    )
    assert calls == 3
    assert r2["out"].output == r1["out"].output


@pytest.mark.parametrize("mode", ["serial", "thread", "process", "dict"])
def test_refused_producer_resume_does_not_mutate_storage(
    tmp_path: Path,
    mode: str,
) -> None:
    p = Pipeline([_split_by_len, _double_cell])
    rf = tmp_path / f"refused_{mode}"
    storage = "dict" if mode == "dict" else "file_array"
    p.map({"x": [1, 1]}, run_folder=rf, parallel=False, storage=storage)

    for f in (rf / "outputs" / "c").glob("*pickle"):
        f.unlink()

    cm: AbstractContextManager[Executor | None] = (
        ThreadPoolExecutor(max_workers=2)
        if mode == "thread"
        else ProcessPoolExecutor(max_workers=2)
        if mode == "process"
        else contextlib.nullcontext()
    )
    with pytest.raises(ValueError, match="use a new `run_folder` or `resume=False`"), cm as ex:
        p.map(
            {"x": [2, 0]},
            run_folder=rf,
            parallel=ex is not None,
            executor=ex,
            storage=storage,
            resume=True,
            resume_validation="skip",
        )

    # Incompatible rows [20, 21] and [] must NEVER be written to storage
    assert list((rf / "outputs" / "c").glob("*pickle")) == []
    with pytest.raises(ValueError, match="missing cells"):
        load_outputs("c", run_folder=rf)


def test_refused_producer_resume_dynamic_parent_shape_change(tmp_path: Path) -> None:
    @pipefunc(output_name="x", mapspec="... -> x[i]", internal_shape="?")
    def _gen(n: int) -> list[int]:
        return [1] * n

    p = Pipeline([_gen, _split_by_len])
    rf = tmp_path / "dyn_parent_change"
    p.map({"n": 2}, run_folder=rf, parallel=False, storage="file_array")

    (rf / "outputs" / "x.cloudpickle").unlink()
    for f in (rf / "outputs" / "c").glob("*.pickle"):
        f.unlink()

    with pytest.raises(ValueError, match="use a new `run_folder` or `resume=False`"):
        p.map(
            {"n": 3},
            run_folder=rf,
            parallel=False,
            storage="file_array",
            resume=True,
            resume_validation="skip",
        )
    assert list((rf / "outputs" / "c").glob("*.pickle")) == []


def test_load_outputs_unresolved_ragged_storage_shape_raises_value_error(tmp_path: Path) -> None:
    @pipefunc(output_name="scale", mapspec="... -> scale[k]", internal_shape="?")
    def _fail_scale() -> list[int]:
        msg = "scale boom"
        raise RuntimeError(msg)

    @pipefunc(output_name="emb", mapspec="docs[i, j*], scale[k] -> emb[i, j*, k]")
    def _emb(docs: int, scale: int) -> int:
        return docs * scale

    p = Pipeline([_fail_scale, _emb])
    rf = tmp_path / "unresolved_ragged"
    with pytest.raises(RuntimeError, match="scale boom"):
        p.map({"docs": [[1, 2], [3]]}, run_folder=rf, parallel=False, storage="file_array")

    # Root layout exists on disk, but `emb` storage shape is still unresolved -> ValueError (not AssertionError)
    with pytest.raises(ValueError, match="incomplete run"):
        load_outputs("emb", run_folder=rf)

    # Producer with unresolved dynamic parent shape -> ValueError ("unresolved shape/layout")
    @pipefunc(output_name="dyn_x", mapspec="... -> dyn_x[i]", internal_shape="?")
    def _fail_dyn_x() -> list[int]:
        msg = "dyn_x boom"
        raise RuntimeError(msg)

    @pipefunc(output_name="rows", mapspec="dyn_x[i] -> rows[i, j*]")
    def _prod_rows(dyn_x: int) -> list[int]:
        return list(range(dyn_x))

    rf_prod = tmp_path / "unresolved_prod"
    with pytest.raises(RuntimeError, match="dyn_x boom"):
        Pipeline([_fail_dyn_x, _prod_rows]).map(
            {},
            run_folder=rf_prod,
            parallel=False,
            storage="file_array",
        )
    with pytest.raises(ValueError, match="unresolved shape/layout"):
        load_outputs("rows", run_folder=rf_prod)


@pytest.mark.parametrize("new_n", [1, 3], ids=["truncate", "expand"])
def test_refused_resume_dynamic_parent_preserves_run_info_and_outputs(
    tmp_path: Path,
    new_n: int,
) -> None:
    p = Pipeline([_gen_dyn, _split_range, _inc10])
    rf = tmp_path / f"dyn_preserve_{new_n}"
    p.map({"n": 2}, run_folder=rf, parallel=False, storage="file_array")

    before_json = (rf / "run_info.json").read_bytes()
    assert load_outputs("c", run_folder=rf).to_list() == [[0], [0, 1]]
    assert load_outputs("d", run_folder=rf).to_list() == [[10], [10, 11]]

    # Delete ONLY dynamic parent output; keep producer & consumer cells intact.
    (rf / "outputs" / "x.cloudpickle").unlink()

    with pytest.raises(ValueError, match="use a new `run_folder` or `resume=False`"):
        p.map(
            {"n": new_n},
            run_folder=rf,
            parallel=False,
            storage="file_array",
            resume=True,
            resume_validation="skip",
        )

    assert (rf / "run_info.json").read_bytes() == before_json
    assert not (rf / "outputs" / "x.cloudpickle").exists()
    assert load_outputs("c", run_folder=rf).to_list() == [[0], [0, 1]]
    assert load_outputs("d", run_folder=rf).to_list() == [[10], [10, 11]]


def test_refused_resume_static_parent_preserves_run_info_and_outputs(tmp_path: Path) -> None:
    p = Pipeline([_split_by_len, _double_cell])
    rf = tmp_path / "static_preserve"
    p.map({"x": [1, 2]}, run_folder=rf, parallel=False, storage="file_array")
    before_json = (rf / "run_info.json").read_bytes()

    with pytest.raises(ValueError, match="Shapes do not match previous run"):
        p.map(
            {"x": [1]},
            run_folder=rf,
            parallel=False,
            storage="file_array",
            resume=True,
            resume_validation="skip",
        )

    assert (rf / "run_info.json").read_bytes() == before_json
    assert load_outputs("c", run_folder=rf).to_list() == [[10], [20, 21]]


def test_refused_resume_ragged_parent_rank_mismatch(tmp_path: Path) -> None:
    p = Pipeline([_split_by_len, _double_cell])
    rf = tmp_path / "rank_mismatch"
    p.map({"x": [1, 2]}, run_folder=rf, parallel=False, storage="file_array")
    before_json = (rf / "run_info.json").read_bytes()

    # Overwrite saved layout with wrong parent_shape rank (2, 1) instead of (2,)
    RaggedLayout.from_lengths((2, 1), [1, 2]).save(rf / "ragged_layouts" / "c.npz")

    with pytest.raises(ValueError, match="use a new `run_folder` or `resume=False`"):
        p.map(
            {"x": [1, 2]},
            run_folder=rf,
            parallel=False,
            storage="file_array",
            resume=True,
            resume_validation="skip",
        )

    assert (rf / "run_info.json").read_bytes() == before_json


def test_valid_resume_dynamic_parent_cached_and_skip_new_input(tmp_path: Path) -> None:
    @pipefunc(output_name="d", mapspec="c[i, j*] -> d[i, j*]")
    def _inc(c: int, offset: int = 10) -> int:
        return c + offset

    p = Pipeline([_gen_dyn, _split_range, _inc])
    rf = tmp_path / "dyn_valid"
    p.map({"n": 2}, run_folder=rf, parallel=False, storage="file_array")
    assert not (rf / "inputs" / "offset.cloudpickle").exists()

    # Case 1: keep x.cloudpickle intact, delete d -> resume resolves all shapes via cached x
    shutil.rmtree(rf / "outputs" / "d")
    res1 = p.map({"n": 2}, run_folder=rf, parallel=False, storage="file_array", resume=True)
    assert res1["d"].output.to_list() == [[10], [10, 11]]
    assert RunInfo.load(rf).resolved_shapes["d"] == (3,)

    # Case 2: resume_validation="skip" with new input `offset` flushes inputs/defaults on valid resume
    shutil.rmtree(rf / "outputs" / "d")
    res2 = p.map(
        {"n": 2, "offset": 100},
        run_folder=rf,
        parallel=False,
        storage="file_array",
        resume=True,
        resume_validation="skip",
    )
    assert res2["d"].output.to_list() == [[100], [100, 101]]
    assert (rf / "inputs" / "offset.cloudpickle").exists()
    assert RunInfo.load(rf).inputs["offset"] == 100
    assert load_outputs("d", run_folder=rf).to_list() == [[100], [100, 101]]


def test_refused_resume_two_dynamic_parents_preserves_run_info_until_all_validated(
    tmp_path: Path,
) -> None:
    @pipefunc(output_name="x1", mapspec="... -> x1[i]", internal_shape="?")
    def _gen1(n1: int) -> list[int]:
        return [i + 1 for i in range(n1)]

    @pipefunc(output_name="x2", mapspec="... -> x2[k]", internal_shape="?")
    def _gen2(n2: int) -> list[int]:
        return [k + 1 for k in range(n2)]

    @pipefunc(output_name="c", mapspec="x1[i], x2[k] -> c[i, k, j*]")
    def _split2d(x1: int, x2: int) -> list[int]:
        return [x1 * 10 + x2] * x1

    p = Pipeline([_gen1, _gen2, _split2d])
    rf = tmp_path / "dyn_2d"
    p.map({"n1": 2, "n2": 2}, run_folder=rf, parallel=False, storage="file_array")
    before_json = (rf / "run_info.json").read_bytes()

    # Keep x1 intact (resolves first!), delete x2, resume with changed n2=3 -> must refuse without touching disk
    (rf / "outputs" / "x2.cloudpickle").unlink()
    with pytest.raises(ValueError, match="use a new `run_folder` or `resume=False`"):
        p.map(
            {"n1": 2, "n2": 3},
            run_folder=rf,
            parallel=False,
            storage="file_array",
            resume=True,
            resume_validation="skip",
        )
    assert (rf / "run_info.json").read_bytes() == before_json
    assert RunInfo.load(rf).inputs["n2"] == 2
    assert not (rf / "outputs" / "x2.cloudpickle").exists()

    # Valid resume with matching n2=2 completes and flushes cleanly
    res = p.map(
        {"n1": 2, "n2": 2},
        run_folder=rf,
        parallel=False,
        storage="file_array",
        resume=True,
    )
    assert res["c"].output.shape == (2, 2, None)


@pytest.mark.parametrize("storage", ["file_array", "zarr_file_array"])
def test_unstarted_map_async_resume_preserves_readable_outputs(
    tmp_path: Path,
    storage: str,
) -> None:
    if storage == "zarr_file_array":
        pytest.importorskip("zarr")

    calls = {"c": 0, "d": 0}

    @pipefunc(output_name="c", mapspec="x[i] -> c[i, j*]")
    def _prod(x: int) -> list[int]:
        calls["c"] += 1
        return list(range(x))

    @pipefunc(output_name="d", mapspec="c[i, j*] -> d[i, j*]")
    def _cons(c: int) -> int:
        calls["d"] += 1
        return c * 10 + 1

    p = Pipeline([_prod, _cons])
    rf = tmp_path / f"unstarted_{storage}"
    inputs = {"x": [2, 0, 1]}
    res1 = p.map(inputs, run_folder=rf, parallel=False, storage=storage)
    assert calls == {"c": 3, "d": 3}

    # Prepare resume run without starting it, discard handle, then immediately load_outputs("d")
    _unstarted = p.map_async(inputs, run_folder=rf, storage=storage, resume=True, start=False)
    assert load_outputs("d", run_folder=rf) == res1["d"].output
    assert RunInfo.load(rf).resolved_shapes["d"] == (3,)

    # Subsequent valid resume still reuses all cached outputs cleanly
    res2 = p.map(inputs, run_folder=rf, parallel=False, storage=storage, resume=True)
    assert res2["d"].output == res1["d"].output
    assert calls == {"c": 3, "d": 3}


def test_unstarted_map_async_resume_dynamic_parent_preserves_disk(tmp_path: Path) -> None:
    p = Pipeline([_gen_dyn, _split_range, _inc10])
    rf = tmp_path / "unstarted_dyn"
    p.map({"n": 2}, run_folder=rf, parallel=False, storage="file_array")
    before_json = (rf / "run_info.json").read_bytes()

    _unstarted = p.map_async(
        {"n": 2},
        run_folder=rf,
        storage="file_array",
        resume=True,
        start=False,
    )
    assert (rf / "run_info.json").read_bytes() == before_json
    assert load_outputs("d", run_folder=rf).to_list() == [[10], [10, 11]]

    # Subsequent valid resume completes cleanly
    res = p.map({"n": 2}, run_folder=rf, parallel=False, storage="file_array", resume=True)
    assert res["d"].output.to_list() == [[10], [10, 11]]


def test_resume_rejects_changed_structured_dtype_root_input(tmp_path: Path) -> None:
    @pipefunc(output_name="y", mapspec="docs[i, j*] -> y[i, j*]")
    def _read_field(docs: Any) -> int:
        return int(docs[0])

    p = Pipeline([_read_field])
    rf = tmp_path / "struct_resume"
    ra_x = RaggedArray(np.array([(1,), (2,)], dtype=[("x", "i4")]), lengths=[2])
    ra_y = RaggedArray(np.array([(1,), (2,)], dtype=[("y", "i4")]), lengths=[2])

    res1 = p.map({"docs": ra_x}, run_folder=rf, parallel=False, storage="file_array")
    assert res1["y"].output.to_list() == [[1, 2]]

    with pytest.raises(ValueError, match="do not match previous run"):
        p.map({"docs": ra_y}, run_folder=rf, parallel=False, storage="file_array", resume=True)

    # Nested-list input storing np.void records in dtype=object also rejected on resume
    rf_obj = tmp_path / "struct_obj_resume"
    nested_x = [list(np.array([(1,)], dtype=[("x", "i4")]))]
    nested_y = [list(np.array([(1,)], dtype=[("y", "i4")]))]
    res_obj = p.map({"docs": nested_x}, run_folder=rf_obj, parallel=False, storage="file_array")
    assert res_obj["y"].output.to_list() == [[1]]
    with pytest.raises(ValueError, match="do not match previous run"):
        p.map(
            {"docs": nested_y},
            run_folder=rf_obj,
            parallel=False,
            storage="file_array",
            resume=True,
        )


class _BadEq:
    def __init__(self, value: int) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        msg = "broken __eq__"
        raise RuntimeError(msg)

    __hash__ = None  # type: ignore[assignment]


@pytest.mark.parametrize("storage", ["file_array", "zarr_file_array"])
def test_resume_rejects_ragged_root_type_and_dtype_changes(
    tmp_path: Path,
    storage: str,
) -> None:
    if storage == "zarr_file_array":
        pytest.importorskip("zarr")

    @pipefunc(output_name="kind", mapspec="docs[i, j*] -> kind[i, j*]")
    def _kind(docs: Any) -> str:
        return type(docs).__name__

    p = Pipeline([_kind])
    rf = tmp_path / f"types_{storage}"
    res1 = p.map({"docs": [[1], [2]]}, run_folder=rf, parallel=False, storage=storage)
    assert res1["kind"].output.to_list() == [["int"], ["int"]]

    modes: tuple[Literal["strict", "auto"], ...] = ("strict", "auto")
    for mode in modes:
        with pytest.raises(ValueError, match="do not match previous run"):
            p.map(
                {"docs": [[True], [2.0]]},
                run_folder=rf,
                parallel=False,
                storage=storage,
                resume=True,
                resume_validation=mode,
            )

    rf_typed = tmp_path / f"typed_{storage}"
    ra_int = RaggedArray(np.array([1, 2], dtype=np.int64), lengths=[1, 1])
    p.map({"docs": ra_int}, run_folder=rf_typed, parallel=False, storage=storage)
    for changed in (
        RaggedArray(np.array([True, True], dtype=bool), lengths=[1, 1]),
        RaggedArray(np.array([1.0, 2.0], dtype=np.float64), lengths=[1, 1]),
    ):
        with pytest.raises(ValueError, match="do not match previous run"):
            p.map(
                {"docs": changed},
                run_folder=rf_typed,
                parallel=False,
                storage=storage,
                resume=True,
                resume_validation="strict",
            )
    res_same = p.map(
        {"docs": ra_int},
        run_folder=rf_typed,
        parallel=False,
        storage=storage,
        resume=True,
        resume_validation="strict",
    )
    assert res_same["kind"].output.to_list() == [["int64"], ["int64"]]


def test_ragged_is_equal_trailing_shape_and_broken_eq_resume(tmp_path: Path) -> None:
    class _Proxy:
        def __getattr__(self, name: str) -> Any:
            msg = f"unexpected attribute lookup: {name}"
            raise AssertionError(msg)

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _Proxy)

        __hash__ = None  # type: ignore[assignment]

    assert is_equal(_Proxy(), _Proxy()) is True
    assert is_equal(RaggedArray.from_nested([[], []]), RaggedArray.from_nested([[], []])) is True
    assert (
        is_equal(
            RaggedArray(np.ones((2, 2)), lengths=[2]),
            RaggedArray(np.ones((2, 3)), lengths=[2]),
        )
        is False
    )
    assert (
        is_equal(
            RaggedArray(np.array([1, 2]), lengths=[1, 1]),
            RaggedArray(np.array([1, 2]), lengths=[2, 0]),
        )
        is False
    )
    assert (
        is_equal(
            RaggedArray.from_nested([[_BadEq(1), 1]]),
            RaggedArray.from_nested([[_BadEq(1), 2]]),
        )
        is False
    )
    with pytest.raises(RuntimeError, match="broken __eq__"):
        is_equal(
            RaggedArray.from_nested([[_BadEq(1)]]),
            RaggedArray.from_nested([[_BadEq(1)]]),
            on_error="raise",
        )

    calls = 0

    @pipefunc(output_name="val", mapspec="docs[i, j*] -> val[i, j*]")
    def _extract(docs: _BadEq) -> int:
        nonlocal calls
        calls += 1
        return docs.value

    p = Pipeline([_extract])
    rf = tmp_path / "broken_eq"
    docs = [[_BadEq(1)], [_BadEq(2)]]
    res1 = p.map({"docs": docs}, run_folder=rf, parallel=False, storage="file_array")
    assert res1["val"].output.to_list() == [[1], [2]]
    assert calls == 2

    with (
        pytest.warns(UserWarning, match="Errors comparing"),
        pytest.raises(ValueError, match="Cannot compare inputs"),
    ):
        p.map(
            {"docs": docs},
            run_folder=rf,
            parallel=False,
            storage="file_array",
            resume=True,
            resume_validation="strict",
        )

    with pytest.warns(UserWarning, match="Errors comparing"):
        res2 = p.map(
            {"docs": docs},
            run_folder=rf,
            parallel=False,
            storage="file_array",
            resume=True,
            resume_validation="auto",
        )
    assert res2["val"].output.to_list() == [[1], [2]]
    assert calls == 2


@pytest.mark.parametrize("storage", ["file_array", "zarr_file_array"])
def test_completed_producer_readable_after_downstream_zip_shape_mismatch(
    tmp_path: Path,
    storage: str,
) -> None:
    if storage == "zarr_file_array":
        pytest.importorskip("zarr")

    @pipefunc(output_name="ra", mapspec="x[i] -> ra[i, j*]")
    def _mk_ra(x: int) -> list[int]:
        return list(range(x))

    @pipefunc(output_name="rb", mapspec="x[i] -> rb[i, j*]")
    def _mk_rb(x: int) -> list[int]:
        return [x * 10]

    @pipefunc(output_name="scale", mapspec="... -> scale[k]", internal_shape="?")
    def _mk_scale(ra: RaggedArray) -> list[int]:
        return [1, ra.size]

    @pipefunc(output_name="out", mapspec="ra[i, j*], rb[i, j*], scale[k] -> out[i, j*, k]")
    def _combine(ra: int, rb: int, scale: int) -> int:
        return (ra + rb) * scale

    p = Pipeline([_mk_ra, _mk_rb, _mk_scale, _combine])
    rf = tmp_path / f"zip_mismatch_{storage}"
    with pytest.raises(ValueError, match="Dimension mismatch"):
        p.map({"x": [1, 2]}, run_folder=rf, parallel=False, storage=storage)

    assert load_outputs("ra", run_folder=rf).to_list() == [[0], [0, 1]]
    assert load_outputs("rb", run_folder=rf).to_list() == [[10], [20]]


def test_resume_ragged_object_floats_and_embedded_ndarrays(tmp_path: Path) -> None:
    modes: tuple[Literal["strict", "auto"], ...] = ("strict", "auto")

    calls = 0

    @pipefunc(output_name="flag", mapspec="docs[i, j*] -> flag[i, j*]")
    def _flag(docs: float) -> bool:
        nonlocal calls
        calls += 1
        return bool(docs > 1.0)

    p_float = Pipeline([_flag])

    # Unchanged object-stored NaN floats resume cleanly on strict and auto
    rf_nan = tmp_path / "obj_nan"
    nan_docs = [[float("nan")], [2.5]]
    assert p_float.map({"docs": nan_docs}, run_folder=rf_nan, parallel=False)[
        "flag"
    ].output.to_list() == [[False], [True]]
    assert calls == 2
    for mode in modes:
        res = p_float.map(
            {"docs": nan_docs},
            run_folder=rf_nan,
            parallel=False,
            resume=True,
            resume_validation=mode,
        )
        assert res["flag"].output.to_list() == [[False], [True]]
    assert calls == 2

    # Tiny float perturbation within 1e-9 rel_tol is rejected on strict and auto
    rf_eps = tmp_path / "obj_eps"
    p_float.map({"docs": [[1.0], [2.5]]}, run_folder=rf_eps, parallel=False)
    for mode in modes:
        with pytest.raises(ValueError, match="do not match previous run"):
            p_float.map(
                {"docs": [[1.0000000001], [2.5]]},
                run_folder=rf_eps,
                parallel=False,
                resume=True,
                resume_validation=mode,
            )

    # Embedded np.ndarray elements: dtype changes rejected; string/object arrays resume strictly
    arr_calls = 0

    @pipefunc(output_name="dt", mapspec="docs[i, j*] -> dt[i, j*]")
    def _dt(docs: np.ndarray) -> str:
        nonlocal arr_calls
        arr_calls += 1
        return str(docs.dtype)

    p_arr = Pipeline([_dt])

    rf_dt = tmp_path / "emb_dtype"
    p_arr.map({"docs": [[np.array([1], dtype=np.int32)]]}, run_folder=rf_dt, parallel=False)
    for mode in modes:
        with pytest.raises(ValueError, match="do not match previous run"):
            p_arr.map(
                {"docs": [[np.array([1.0], dtype=np.float32)]]},
                run_folder=rf_dt,
                parallel=False,
                resume=True,
                resume_validation=mode,
            )

    rf_str = tmp_path / "emb_str"
    str_docs = [[np.array(["a", "b"])]]
    p_arr.map({"docs": str_docs}, run_folder=rf_str, parallel=False)
    before = arr_calls
    res_str = p_arr.map(
        {"docs": str_docs},
        run_folder=rf_str,
        parallel=False,
        resume=True,
        resume_validation="strict",
    )
    assert res_str["dt"].output.to_list() == [["<U1"]]
    assert arr_calls == before

    rf_obj = tmp_path / "emb_obj"
    obj_docs = [[np.array([1, "a"], dtype=object)]]
    p_arr.map({"docs": obj_docs}, run_folder=rf_obj, parallel=False)
    before = arr_calls
    res_obj = p_arr.map(
        {"docs": obj_docs},
        run_folder=rf_obj,
        parallel=False,
        resume=True,
        resume_validation="strict",
    )
    assert res_obj["dt"].output.to_list() == [["object"]]
    assert arr_calls == before

    with pytest.raises(ValueError, match="do not match previous run"):
        p_arr.map(
            {"docs": [[np.array([True, "a"], dtype=object)]]},
            run_folder=rf_obj,
            parallel=False,
            resume=True,
            resume_validation="strict",
        )


class _Box(NamedTuple):
    arr: np.ndarray


@pytest.mark.parametrize("scheduling_strategy", ["generation", "eager"])
@pytest.mark.parametrize("return_results", [True, False])
def test_sync_producer_readable_when_sibling_fails_in_same_generation(
    tmp_path: Path,
    scheduling_strategy: Literal["generation", "eager"],
    return_results: bool,
) -> None:
    @pipefunc(output_name="a", mapspec="x[i] -> a[i, j*]")
    def _prod_a(x: int) -> list[int]:
        return list(range(x))

    @pipefunc(output_name="b", mapspec="x[i] -> b[i]")
    def _fail_b(x: int) -> int:
        msg = f"boom {x}"
        raise ValueError(msg)

    p = Pipeline([_prod_a, _fail_b])
    rf = tmp_path / f"sib_{scheduling_strategy}_{return_results}"
    with pytest.raises(ValueError, match="boom"):
        p.map(
            {"x": [2, 1]},
            run_folder=rf,
            parallel=False,
            storage="file_array",
            scheduling_strategy=scheduling_strategy,
            return_results=return_results,
        )
    assert load_outputs("a", run_folder=rf).to_list() == [[0, 1], [0]]


def test_sync_producer_partial_resume_readable_when_sibling_fails(tmp_path: Path) -> None:
    fail_a = True

    @pipefunc(output_name="a", mapspec="x[i] -> a[i, j*]")
    def _prod_a(x: int) -> list[int]:
        if fail_a and x == 1:
            msg = "partial fail"
            raise ValueError(msg)
        return list(range(x))

    @pipefunc(output_name="b", mapspec="x[i] -> b[i]")
    def _fail_b(x: int) -> int:
        msg = f"sibling boom {x}"
        raise ValueError(msg)

    p = Pipeline([_prod_a, _fail_b])
    rf = tmp_path / "partial_sib"
    # Run 1 writes a[0] to disk then fails on a[1] before a.npz exists
    with pytest.raises(ValueError, match="partial fail"):
        p.map({"x": [2, 1]}, run_folder=rf, parallel=False, storage="file_array")
    assert not (rf / "ragged_layouts" / "a.npz").exists()

    # Run 2 resumes: a[0] is existing, a[1] computes synchronously, then sibling b fails
    fail_a = False
    with pytest.raises(ValueError, match="sibling boom"):
        p.map({"x": [2, 1]}, run_folder=rf, parallel=False, storage="file_array", resume=True)
    assert load_outputs("a", run_folder=rf).to_list() == [[0, 1], [0]]


def test_ragged_array_equality_nested_containers_with_ndarrays(tmp_path: Path) -> None:
    @pipefunc(output_name="cells", mapspec="x[i] -> cells[i, j*]")
    def _make(x: int) -> list[Any]:
        return [
            {"box": np.array([x, float("nan")])},
            [np.array([x, x + 1])],
            (np.array([x, x + 2]),),
            _Box(np.array([x, x + 3])),
        ]

    p = Pipeline([_make])
    rf = tmp_path / "nested_ndarrays"
    res = p.map({"x": [1, 2]}, run_folder=rf, parallel=False, storage="file_array")
    orig = res["cells"].output
    loaded = load_outputs("cells", run_folder=rf)
    assert loaded == orig

    # Unequal values, dict keys, sequence lengths, container types, and OrderedDict order
    assert RaggedArray.from_nested([[{"box": np.array([1, 2])}]]) != RaggedArray.from_nested(
        [[{"box": np.array([1, 3])}]],
    )
    assert RaggedArray.from_nested([[{"box": np.array([1, 2])}]]) != RaggedArray.from_nested(
        [[{"other": np.array([1, 2])}]],
    )
    assert RaggedArray.from_nested([[[np.array([1, 2])]]]) != RaggedArray.from_nested(
        [[[np.array([1, 2]), np.array([3, 4])]]],
    )
    assert RaggedArray.from_nested([[[np.array([1, 2])]]]) != RaggedArray.from_nested(
        [[(np.array([1, 2]),)]],
    )
    assert RaggedArray.from_nested(
        [[OrderedDict([("a", 1), ("b", 2)])]],
    ) != RaggedArray.from_nested(
        [[OrderedDict([("b", 2), ("a", 1)])]],
    )

    # Resume validation with dict/ndarray cells also succeeds cleanly
    @pipefunc(output_name="s", mapspec="docs[i, j*] -> s[i, j*]")
    def _sum_box(docs: dict[str, np.ndarray]) -> int:
        return int(docs["box"].sum())

    p_in = Pipeline([_sum_box])
    rf_in = tmp_path / "dict_root_resume"
    docs = [[{"box": np.array([1, 2])}]]
    assert p_in.map({"docs": docs}, run_folder=rf_in, parallel=False)["s"].output.to_list() == [[3]]
    assert p_in.map(
        {"docs": docs},
        run_folder=rf_in,
        parallel=False,
        resume=True,
        resume_validation="strict",
    )["s"].output.to_list() == [[3]]


@pytest.mark.parametrize("mode", ["process", "thread"])
def test_parallel_producer_readable_when_sibling_fails_and_resumes(
    tmp_path: Path,
    mode: Literal["process", "thread"],
) -> None:
    rf = tmp_path / f"par_sib_{mode}"
    if mode == "process":
        with pytest.raises(ValueError, match="sibling boom"):
            Pipeline([_rows_producer, _always_fail_a]).map({"x": [2, 1]}, run_folder=rf)
    else:
        with (
            ThreadPoolExecutor(max_workers=1) as ex,
            pytest.raises(ValueError, match="sibling boom"),
        ):
            Pipeline([_rows_producer, _always_fail_a]).map(
                {"x": [2, 1]},
                run_folder=rf,
                executor=ex,
            )

    assert load_outputs("rows", run_folder=rf).to_list() == [[0, 1], [0]]

    # Resume with fixed sibling reuses cached producer rows (0 recomputations) and writes rows.npz
    res = Pipeline([_rows_must_not_run, _fixed_a]).map(
        {"x": [2, 1]},
        run_folder=rf,
        parallel=False,
        resume=True,
    )
    assert res["rows"].output.to_list() == [[0, 1], [0]]
    assert res["a"].output.tolist() == [12, 11]
    assert (rf / "ragged_layouts" / "rows.npz").exists()
