"""Tests for Ragged Arrays v1: continue error handling, resume, persistence, and partial loads."""

from __future__ import annotations

import shutil
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
import pytest

from pipefunc import Pipeline, pipefunc
from pipefunc.exceptions import ErrorSnapshot, PropagatedErrorSnapshot
from pipefunc.map import RaggedArray, load_all_outputs, load_outputs
from pipefunc.map._run_info import RunInfo

if TYPE_CHECKING:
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


@pipefunc(output_name="whole_chunks")
def _whole_chunks(chunks: RaggedArray) -> int:
    return chunks.size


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

    # Whole-array consumers are skipped with PropagatedErrorSnapshot (Gap G2)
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

    # Slurm-style local routing (is_slurm_executor=True) with continue
    monkeypatch.setattr("pipefunc.map._run.is_slurm_executor", lambda _ex: True)
    with ThreadPoolExecutor(max_workers=2) as ex:
        r_slurm = p.map(
            {"x": [2, -1, 3]},
            run_folder=tmp_path / "slurm_err",
            executor=ex,
            storage="file_array",
            error_handling="continue",
        )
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
    with pytest.raises(ValueError, match="use `resume=False`"):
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
    p.map({"x": [2, 0, 2]}, run_folder=rf, parallel=False, storage="file_array")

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

    # 3. Missing layout file -> ValueError ("layout missing") for both producer and consumer
    (rf / "ragged_layouts" / "chunks.npz").unlink()
    with pytest.raises(ValueError, match="layout missing"):
        load_outputs("chunks", run_folder=rf)
    with pytest.raises(ValueError, match="layout missing"):
        load_outputs("emb", run_folder=rf)

    # RunInfo.load still succeeds cleanly without ragged_layouts dir
    shutil.rmtree(rf / "ragged_layouts")
    ri = RunInfo.load(rf)
    assert ri.ragged_layouts == {}
