"""Tests for Ragged Arrays v1: core types, MapSpec grammar, execution, and v1 guards."""

from __future__ import annotations

import asyncio
import copy
import copyreg
import io
import pickle
import re
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import cloudpickle
import numpy as np
import pytest

import pipefunc
from pipefunc import NestedPipeFunc, Pipeline
from pipefunc import pipefunc as pipefunc_decorator
from pipefunc.exceptions import ErrorSnapshot, PropagatedErrorSnapshot
from pipefunc.map import (
    MapSpec,
    RaggedArray,
    load_all_outputs,
    load_dataframe,
    load_outputs,
    load_xarray_dataset,
    storage_registry,
)
from pipefunc.map._mapspec import ArraySpec
from pipefunc.map._ragged import RaggedLayout, as_row
from pipefunc.map._run_info import RunInfo
from pipefunc.resources import Resources

if TYPE_CHECKING:
    from pathlib import Path

storage_options = list(storage_registry)


# ---------------------------------------------------------------------------
# Module-level picklable PipeFuncs (for ProcessPoolExecutor tests)
# ---------------------------------------------------------------------------


@pipefunc_decorator(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
def _split(x: int) -> list[int]:
    return [10 * x + k for k in range(x)]


@pipefunc_decorator(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
def _embed(chunks: int) -> float:
    return chunks + 0.5


@pipefunc_decorator(output_name="s", mapspec="emb[i, :] -> s[i]")
def _sum_row(emb: np.ndarray) -> float:
    return float(sum(emb))


@pipefunc_decorator(output_name="grand")
def _grand(s: np.ndarray, emb: RaggedArray) -> tuple[float, int]:
    return float(sum(s)), len(emb)


@pipefunc_decorator(output_name="joined", mapspec="chunks[i, j*], meta[i] -> joined[i, j*]")
def _join_meta(chunks: int, meta: str) -> str:
    return f"{meta}:{chunks}"


@pipefunc_decorator(output_name="x", mapspec="... -> x[i]", internal_shape="?")
def _dynamic_docs(n: int) -> list[int]:
    return list(range(n))


# ===========================================================================
# 1. RaggedLayout, as_row, and RaggedArray unit tests
# ===========================================================================


def test_public_exports() -> None:
    assert pipefunc.RaggedArray is RaggedArray


def test_ragged_layout_basics_and_validation(tmp_path: Path) -> None:
    layout = RaggedLayout.from_lengths((2, 2), [[2, 0], [1, 3]])
    assert layout.parent_shape == (2, 2)
    assert layout.total == 6
    assert layout.offsets.tolist() == [0, 2, 2, 3, 6]
    assert layout.lengths.tolist() == [[2, 0], [1, 3]]
    assert not layout.offsets.flags.writeable
    assert layout.locate(0) == (0, 0)
    assert layout.locate(1) == (0, 1)
    assert layout.locate(2) == (2, 0)
    assert layout.locate(5) == (3, 2)
    with pytest.raises(IndexError, match="out of range"):
        layout.locate(-1)
    with pytest.raises(IndexError, match="out of range"):
        layout.locate(6)

    assert layout == RaggedLayout((2, 2), [0, 2, 2, 3, 6])
    assert layout != RaggedLayout((4,), [0, 2, 2, 3, 6])
    assert layout.__eq__("not a layout") is NotImplemented
    assert copy.deepcopy(layout) is layout
    assert pickle.loads(pickle.dumps(layout)) == layout  # noqa: S301
    assert "parent_shape=(2, 2)" in repr(layout)
    assert "total=6" in repr(layout)

    path = tmp_path / "nested" / "layout.npz"
    layout.save(path)
    assert RaggedLayout.load(path) == layout

    # Validation errors on __init__
    with pytest.raises(ValueError, match="Invalid `parent_shape`"):
        RaggedLayout((), [0])
    with pytest.raises(ValueError, match="Invalid `parent_shape`"):
        RaggedLayout((-1,), [0])
    with pytest.raises(ValueError, match="1-D integer array"):
        RaggedLayout((1,), [[0, 1]])
    with pytest.raises(ValueError, match="1-D integer array"):
        RaggedLayout((1,), [0.0, 1.0])
    with pytest.raises(ValueError, match="1-D integer array"):
        RaggedLayout((1,), np.array([False, True]))
    with pytest.raises(ValueError, match="Invalid `offsets`"):
        RaggedLayout((2,), [0, 1])
    with pytest.raises(ValueError, match="Invalid `offsets`"):
        RaggedLayout((1,), [1, 2])
    with pytest.raises(ValueError, match="Invalid `offsets`"):
        RaggedLayout((2,), [0, 3, 2])

    # Validation errors on from_lengths
    with pytest.raises(TypeError, match="must contain integers"):
        RaggedLayout.from_lengths((2,), [1.5, 2.0])
    with pytest.raises(TypeError, match="must contain integers"):
        RaggedLayout.from_lengths((2,), [True, False])
    with pytest.raises(ValueError, match="non-negative lengths"):
        RaggedLayout.from_lengths((2,), [1, -1])
    with pytest.raises(ValueError, match="non-negative lengths"):
        RaggedLayout.from_lengths((2,), [1, 2, 3])


def test_ragged_layout_save_atomic_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layout = RaggedLayout.from_lengths((2,), [1, 2])
    target = tmp_path / "c.npz"

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(np, "savez", _boom)
    with pytest.raises(OSError, match="disk full"):
        layout.save(target)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "bad_row",
    [
        "bare string",
        b"bytes",
        bytearray(b"abc"),
        {"k": 1},
        {1, 2},
        42,
        np.array(5),
        (x for x in [1]),
    ],
)
def test_as_row_rejects_disallowed_types(bad_row: Any) -> None:
    with pytest.raises(TypeError, match="list, tuple, or ndarray"):
        as_row(bad_row)


def test_as_row_valid_types() -> None:
    list_row = as_row([[1, 2], [3, 4]])
    assert isinstance(list_row, np.ndarray)
    assert list_row.dtype == object
    assert list_row.shape == (2,)

    tuple_row = as_row((10, 20))
    assert tuple_row.shape == (2,)
    assert tuple_row.tolist() == [10, 20]

    arr = np.array([1, 2, 3])
    assert as_row(arr) is arr

    snap = ErrorSnapshot(lambda: None, ValueError("x"), (), {})
    prop = PropagatedErrorSnapshot(
        error_info={},
        skipped_function=lambda: None,
        reason="input_is_error",
        attempted_kwargs={},
    )
    assert as_row(snap) is snap
    assert as_row(prop) is prop


def test_ragged_array_construction_api_and_methods() -> None:
    ra = RaggedArray([10, 20, 30, 40], lengths=[2, 0, 2])
    assert ra.parent_shape == (3,)
    assert ra.shape == (3, None)
    assert ra.ndim == 2
    assert np.issubdtype(ra.dtype, np.integer)
    assert ra.size == 4
    assert len(ra) == 3
    assert ra.lengths.tolist() == [2, 0, 2]
    assert ra.offsets.tolist() == [0, 2, 2, 4]
    assert ra[0].tolist() == [10, 20]
    assert ra[1].tolist() == []
    assert ra[-1].tolist() == [30, 40]
    assert ra[np.int64(2)].tolist() == [30, 40]
    assert [row.tolist() for row in ra] == [[10, 20], [], [30, 40]]
    assert [row.tolist() for row in ra.iter_rows()] == [[10, 20], [], [30, 40]]
    assert ra.to_list() == [[10, 20], [], [30, 40]]

    cast = ra.astype(np.float64)
    assert cast.dtype == np.float64
    assert cast.to_list() == [[10.0, 20.0], [], [30.0, 40.0]]
    assert pickle.loads(pickle.dumps(ra)) == ra  # noqa: S301
    assert "RaggedArray(shape=(3, None), lengths=[2, 0, 2]" in repr(ra)

    # Inhomogeneous list values fall back to 1-D object array
    inhom = RaggedArray([[1, 2], [3]], lengths=[1, 1])
    assert inhom.dtype == object
    assert inhom.to_list() == [[[1, 2]], [[3]]]

    # Existing ndarray values kept directly
    vals = np.arange(6, dtype=np.float32).reshape(3, 2)
    ra2d = RaggedArray(vals, lengths=[1, 2])
    assert ra2d.values is vals
    assert ra2d.shape == (2, None, 2)
    assert ra2d.ndim == 3
    assert ra2d.size == 6

    # Keyword-only lengths and parent_ndim
    with pytest.raises(TypeError):
        RaggedArray([1, 2], [2])  # type: ignore[misc]
    with pytest.raises(TypeError):
        RaggedArray.from_nested([[1]], 1)  # type: ignore[misc]

    # Constructor validation
    with pytest.raises(ValueError, match="at least 1-dimensional"):
        RaggedArray([1, 2], lengths=2)
    with pytest.raises(ValueError, match="first axis"):
        RaggedArray([1, 2, 3], lengths=[1, 1])
    with pytest.raises(ValueError, match="first axis"):
        RaggedArray(np.array(5), lengths=[0])

    # Indexing errors
    with pytest.raises(TypeError, match="integer index"):
        _ = ra[0:2]  # type: ignore[index]
    with pytest.raises(TypeError, match="integer index"):
        _ = ra[True]  # type: ignore[index]
    with pytest.raises(TypeError, match="integer index"):
        _ = ra[0, 0]
    with pytest.raises(IndexError, match="out of bounds"):
        _ = ra[3]
    with pytest.raises(IndexError, match="out of bounds"):
        _ = ra[-4]


def test_ragged_array_from_nested_and_equality() -> None:
    # 1-parent nested list, tuple, typed ndarrays, mixed ndarrays, empty
    r1 = RaggedArray.from_nested([[1, 2], [], [3]])
    assert r1.to_list() == [[1, 2], [], [3]]
    assert RaggedArray.from_nested(r1, parent_ndim=1) is r1

    with pytest.raises(ValueError, match="parent_ndim"):
        RaggedArray.from_nested(r1, parent_ndim=2)
    with pytest.raises(ValueError, match="parent_ndim"):
        RaggedArray.from_nested([[1]], parent_ndim=0)

    r_typed = RaggedArray.from_nested([np.array([1, 2]), np.array([], dtype=int), np.array([3])])
    assert r_typed.dtype != object
    assert r_typed == r1  # typed vs object comparison!

    r_mixed_shape = RaggedArray.from_nested([np.ones((1, 2)), np.ones((1, 3))])
    assert r_mixed_shape.dtype == object

    r_empty = RaggedArray.from_nested([])
    assert r_empty.parent_shape == (0,)
    assert r_empty.to_list() == []

    # 2-parent nested lists and indexing
    r2 = RaggedArray.from_nested([[[1, 2], []], [[3], [4, 5, 6]]], parent_ndim=2)
    assert r2.parent_shape == (2, 2)
    assert r2.lengths.tolist() == [[2, 0], [1, 3]]
    assert r2[1, 1].tolist() == [4, 5, 6]
    assert r2[-1, -2].tolist() == [3]
    assert r2.to_list() == [[[1, 2], []], [[3], [4, 5, 6]]]
    assert [row.tolist() for row in r2.iter_rows()] == [[1, 2], [], [3], [4, 5, 6]]
    with pytest.raises(NotImplementedError, match=r"\.iter_rows\(\)"):
        iter(r2)

    # Empty 2-parent list and empty 2-parent ndarray
    r2_empty = RaggedArray.from_nested([], parent_ndim=2)
    assert r2_empty.parent_shape == (0, 0)
    assert r2_empty.to_list() == []

    r2_empty_arr = RaggedArray.from_nested(np.empty((0, 3), dtype=object), parent_ndim=2)
    assert r2_empty_arr.parent_shape == (0, 3)

    # Irregular parent dimensions rejected
    with pytest.raises(ValueError, match="Inconsistent parent dimensions"):
        RaggedArray.from_nested([[[1]], [[2], [3]]], parent_ndim=2)
    with pytest.raises(TypeError, match="Expected nested"):
        RaggedArray.from_nested(42)
    with pytest.raises(TypeError, match="Expected nested"):
        RaggedArray.from_nested(np.array(42))

    # Equality edge cases: NaN, nested ndarrays, shape mismatch, value mismatch, non-RaggedArray
    a_nan = RaggedArray(np.array([1.0, np.nan]), lengths=[2])
    b_nan = RaggedArray(np.array([1.0, np.nan], dtype=object), lengths=[2])
    assert a_nan == b_nan
    assert a_nan == RaggedArray(np.array([1.0, np.nan]), lengths=[2])
    assert a_nan != RaggedArray(np.array([1.0, 2.0], dtype=object), lengths=[2])

    a_arr = RaggedArray.from_nested([[np.array([1, 2])]])
    b_arr = RaggedArray.from_nested([[np.array([1, 2])]])
    c_arr = RaggedArray.from_nested([[np.array([1, 3])]])
    d_scalar = RaggedArray.from_nested([[1]])
    assert a_arr == b_arr
    assert a_arr != c_arr
    assert a_arr != d_scalar
    assert RaggedArray(np.ones((2, 2)), lengths=[2]) != RaggedArray(np.ones((2, 3)), lengths=[2])
    assert r1.__eq__([[1, 2], [], [3]]) is NotImplemented
    assert (r1 == [[1, 2], [], [3]]) is False


def test_ragged_array_equality_dtypes_and_mixed_rows() -> None:
    # String/unicode and datetime64 equality (no TypeError on NumPy 2.x)
    rs1 = RaggedArray.from_nested([np.array(["a", "b"]), np.array(["c"])])
    rs2 = RaggedArray.from_nested([np.array(["a", "b"]), np.array(["c"])])
    rs3 = RaggedArray.from_nested([np.array(["a", "x"]), np.array(["c"])])
    assert rs1.dtype.kind == "U"
    assert rs1 == rs2
    assert rs1 != rs3
    rdt1 = RaggedArray(
        np.array([np.datetime64("2025-01-01"), np.datetime64("NaT", "D")]),
        lengths=[2],
    )
    rdt2 = RaggedArray(
        np.array([np.datetime64("2025-01-01"), np.datetime64("NaT", "D")]),
        lengths=[2],
    )
    assert rdt1 == rdt2

    # Mixed-dtype ndarray rows fall back to dtype=object without coercion; empty rows don't coerce
    r_int_str = RaggedArray.from_nested([np.array([1]), np.array(["a"])])
    assert r_int_str.dtype == object
    assert r_int_str.to_list() == [[1], ["a"]]
    assert isinstance(r_int_str[0][0], int | np.integer)
    r_sign = RaggedArray.from_nested(
        [np.array([1], dtype=np.int64), np.array([2], dtype=np.uint64)],
    )
    assert r_sign.dtype == object
    assert r_sign.to_list() == [[1], [2]]
    r_with_empty = RaggedArray.from_nested([np.array([1, 2], dtype=np.int64), np.array([])])
    assert r_with_empty.dtype == np.int64
    assert r_with_empty.to_list() == [[1, 2], []]


# ===========================================================================
# 2. MapSpec & ArraySpec grammar, lowering, and validation rules
# ===========================================================================


def test_mapspec_ragged_parsing_properties_and_lowering() -> None:
    # Non-ragged mapspec: lowered returns self
    assert pickle.loads(pickle.dumps(ArraySpec("a", ("i", "j*")))).ragged_axis == 1  # noqa: S301

    reg = MapSpec.from_string("x[i] -> y[i]")
    assert reg.ragged_group is None
    assert not reg.is_ragged_producer
    assert reg.lowered is reg
    assert reg.inputs[0].ragged_axis is None

    # Producer
    prod = MapSpec.from_string("x[i] -> c[i, j*]")
    assert str(prod) == "x[i] -> c[i, j*]"
    assert prod.ragged_group == ("i", "j*")
    assert prod.is_ragged_producer
    assert str(prod.lowered) == "x[i] -> c[i]"

    # Mixed producer (both output orderings!)
    m1 = MapSpec.from_string("x[i] -> c[i, j*], n[i]")
    m2 = MapSpec.from_string("x[i] -> n[i], c[i, j*]")
    assert m1.output_indices == ("i", "j*")
    assert m2.output_indices == ("i", "j*")
    assert str(m1.lowered) == "x[i] -> c[i], n[i]"
    assert str(m2.lowered) == "x[i] -> n[i], c[i]"

    # Multi-parent producer
    mp = MapSpec.from_string("x[i], y[k] -> mp[i, k, j*]")
    assert mp.ragged_group == ("i", "k", "j*")
    assert str(mp.lowered) == "x[i], y[k] -> mp[i, k]"

    # Consumer with parent join, trailing broadcast, and parent slice
    cons = MapSpec.from_string("c[i, j*], meta[i], scale[k], w[i, :] -> o[i, j*, k]")
    assert not cons.is_ragged_producer
    assert cons.ragged_group == ("i", "j*")
    assert str(cons.lowered) == "c[j], meta[j], scale[k], w[j, :] -> o[j, k]"

    # Consumer reducing trailing axis
    red_t = MapSpec.from_string("o[i, j*, :] -> q[i, j*]")
    assert str(red_t.lowered) == "o[j, :] -> q[j]"

    # Pipeline.mapspec_axes keeps dict[str, tuple[str, ...]]
    p = Pipeline([_split, _embed, _sum_row])
    assert p.mapspec_axes == {
        "x": ("i",),
        "chunks": ("i", "j*"),
        "emb": ("i", "j*"),
        "s": ("i",),
    }


@pytest.mark.parametrize(
    ("spec_str", "exc", "match"),
    [
        # A1: nested ragged
        ("x[i] -> a[i, j*, k*]", NotImplementedError, "Nested ragged"),
        ("a[i, j*, k*] -> b[i, j*, k*]", NotImplementedError, "Nested ragged"),
        # A2: invalid star identifier
        ("x[i] -> a[i, *]", ValueError, "valid Python identifier"),
        ("x[i] -> a[i, 1*]", ValueError, "valid Python identifier"),
        # A3: zero parents or ':' left of star
        ("... -> c[j*]", ValueError, "at least one parent axis"),
        ("c[j*] -> e[j*]", ValueError, "at least one parent axis"),
        ("a[:, j*] -> b[:, j*]", NotImplementedError, "Slicing"),
        ("a[i, :, j*] -> b[i, :, j*]", NotImplementedError, "Slicing"),
        # M1: mismatched groups
        ("a[i, j*], b[k, j*] -> c[i, j*]", NotImplementedError, "same parent axes"),
        ("x[i] -> a[i, j*], b[i, k*]", NotImplementedError, "same parent axes"),
        # M2: plain j next to j*
        ("a[i, j*] -> b[i, j]", ValueError, "regular axis"),
        ("x[i, j] -> c[i, j*]", ValueError, "regular axis"),
        # M3: producer rules
        ("... -> c[i, j*]", NotImplementedError, "bind all parent axes"),
        ("x[i] -> c[i, j*, k]", NotImplementedError, "Unsupported ragged producer output"),
        ("x[i], y[k] -> c[i, j*, k]", NotImplementedError, "Unsupported ragged producer output"),
        ("x[i] -> c[i, j*], n[i, k]", NotImplementedError, "Unsupported ragged producer output"),
        # M4: consumer rules
        (
            "s[k], a[i, j*] -> o[k, i, j*]",
            NotImplementedError,
            "leading broadcast axes are not supported",
        ),
        ("a[i, j*] -> o[i, j*, m]", NotImplementedError, "Internal axes after ragged axis"),
        ("a[i, j*] -> o[i]", NotImplementedError, "must start with ragged group"),
        # Existing output checks preserved for multi-output + ragged ':' outputs rejected
        ("x[i] -> a[:], b[i]", ValueError, "no ':'"),
        ("x[i] -> a[i], b[:]", ValueError, "identical indices"),
        ("x[i] -> c[i, j*], n[i, :]", NotImplementedError, "Unsupported ragged producer output"),
        ("x[i] -> c[i, j*, :]", NotImplementedError, "Unsupported ragged producer output"),
        ("a[i, j*] -> o[i, j*, :]", NotImplementedError, "Internal axes after ragged axis"),
        ("a[i, j*] -> o[i, :]", NotImplementedError, "must start with ragged group"),
        ("a[i, j*], s[k] -> e1[i, j*, k], e2[i, j*]", ValueError, "identical indices"),
        ("c[i, j*], meta[i] -> d[i, j*, i]", ValueError, "Repeated axis"),
        ("a[i, i, j*] -> b[i, i, j*]", ValueError, "Repeated axis"),
    ],
)
def test_mapspec_ragged_validation_errors(
    spec_str: str,
    exc: type[Exception],
    match: str,
) -> None:
    with pytest.raises(exc, match=match):
        MapSpec.from_string(spec_str)


# ===========================================================================
# 3. End-to-end execution matrix
# ===========================================================================


@pytest.mark.parametrize("storage", storage_options)
def test_core_pipeline_all_storage_backends(storage: str, tmp_path: Path) -> None:
    p = Pipeline([_split, _embed, _sum_row, _grand])
    run_folder = tmp_path / storage
    res = p.map({"x": [2, 0, 3]}, run_folder=run_folder, parallel=False, storage=storage)

    assert isinstance(res["chunks"].output, RaggedArray)
    assert res["chunks"].output.to_list() == [[20, 21], [], [30, 31, 32]]
    assert isinstance(res["emb"].output, RaggedArray)
    assert res["emb"].output.to_list() == [[20.5, 21.5], [], [30.5, 31.5, 32.5]]
    assert res["s"].output.tolist() == [42.0, 0.0, 94.5]
    assert res["grand"].output == (136.5, 3)

    # ResultDict.type_cast via RaggedArray.astype
    cast_res = res.type_cast(inplace=False)
    assert cast_res["emb"].output.dtype == np.float64

    # Disk loaders (only for persistent backends)
    if storage in {"file_array", "zarr_file_array"}:
        loaded_c, loaded_e, loaded_s = load_outputs("chunks", "emb", "s", run_folder=run_folder)
        assert loaded_c == res["chunks"].output
        assert loaded_e == res["emb"].output
        assert loaded_s.tolist() == [42.0, 0.0, 94.5]
        all_out = load_all_outputs(run_folder)
        assert all_out["chunks"] == res["chunks"].output
        assert all_out["emb"] == res["emb"].output
        assert all_out["grand"] == (136.5, 3)


@pytest.mark.parametrize("storage", storage_options)
@pytest.mark.parametrize("x_vals", [[0, 0, 0], []])
def test_all_empty_and_zero_parents_all_storage(
    storage: str,
    x_vals: list[int],
    tmp_path: Path,
) -> None:
    p = Pipeline([_split, _embed, _sum_row, _grand])
    run_folder = tmp_path / f"{storage}_{len(x_vals)}"
    res = p.map({"x": x_vals}, run_folder=run_folder, parallel=False, storage=storage)
    assert res["chunks"].output.to_list() == [[] for _ in x_vals]
    assert res["emb"].output.to_list() == [[] for _ in x_vals]
    assert res["s"].output.tolist() == [0.0 for _ in x_vals]
    assert res["grand"].output == (0.0, len(x_vals))
    if storage in {"file_array", "zarr_file_array"}:
        assert load_outputs("emb", run_folder=run_folder) == res["emb"].output


@pytest.mark.parametrize("strategy", ["generation", "eager"])
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("x_vals", [[2, 0, 3], [0, 0], []])
def test_all_four_runners_and_empty_cases(
    strategy: str,
    use_async: bool,
    x_vals: list[int],
    tmp_path: Path,
) -> None:
    p = Pipeline([_split, _embed, _sum_row])
    if use_async:

        async def _run() -> Any:
            runner = p.map_async(
                {"x": x_vals},
                run_folder=tmp_path,
                scheduling_strategy=strategy,  # type: ignore[arg-type]
                storage="file_array",
            )
            return await runner.task

        res = asyncio.run(_run())
    else:
        res = p.map(
            {"x": x_vals},
            run_folder=tmp_path,
            parallel=False,
            scheduling_strategy=strategy,  # type: ignore[arg-type]
            storage="file_array",
        )
    expected_emb = [[10 * x + k + 0.5 for k in range(x)] for x in x_vals]
    assert res["emb"].output.to_list() == expected_emb
    assert res["s"].output.tolist() == [float(sum(row)) for row in expected_emb]


def test_executors_chunksizes_return_results_false_and_progress(tmp_path: Path) -> None:
    p = Pipeline([_split, _embed, _sum_row])

    # ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as ex:
        res_t = p.map({"x": [2, 0, 3]}, executor=ex, storage="dict")
    assert res_t["emb"].output.to_list() == [[20.5, 21.5], [], [30.5, 31.5, 32.5]]

    # ProcessPoolExecutor + chunksizes + parent join
    p_join = Pipeline([_split, _join_meta])
    with ProcessPoolExecutor(max_workers=2) as ex:
        res_p = p_join.map(
            {"x": [2, 0, 3], "meta": ["a", "b", "c"]},
            run_folder=tmp_path / "proc",
            executor=ex,
            chunksizes=2,
            storage="file_array",
        )
    assert res_p["joined"].output.to_list() == [
        ["a:20", "a:21"],
        [],
        ["c:30", "c:31", "c:32"],
    ]

    # ProcessPoolExecutor + return_results=False + load_outputs
    rf_nr = tmp_path / "no_results"
    with ProcessPoolExecutor(max_workers=2) as ex:
        res_nr = p.map(
            {"x": [2, 0, 3]},
            run_folder=rf_nr,
            executor=ex,
            return_results=False,
            storage="file_array",
        )
    assert res_nr == {}
    assert load_outputs("emb", run_folder=rf_nr).to_list() == [
        [20.5, 21.5],
        [],
        [30.5, 31.5, 32.5],
    ]
    assert load_outputs("s", run_folder=rf_nr).tolist() == [42.0, 0.0, 94.5]

    # Headless progress (non-empty and total == 0)
    res_prog = p.map({"x": [2, 0, 3]}, parallel=False, storage="dict", show_progress="headless")
    assert res_prog["s"].output.tolist() == [42.0, 0.0, 94.5]
    res_prog0 = p.map({"x": [0, 0]}, parallel=False, storage="dict", show_progress="headless")
    assert res_prog0["s"].output.tolist() == [0.0, 0.0]


def test_producer_row_types_and_multi_output_patterns(tmp_path: Path) -> None:
    # Typed 1-D & 2-D ndarray rows and tuple rows
    @pipefunc_decorator(output_name="c1", mapspec="x[i] -> c1[i, j*]")
    def _np1d(x: int) -> np.ndarray:
        return np.arange(x, dtype=np.float64)

    @pipefunc_decorator(output_name="c2", mapspec="x[i] -> c2[i, j*]")
    def _np2d(x: int) -> np.ndarray:
        return np.ones((x, 2), dtype=np.int64)

    @pipefunc_decorator(output_name="e2", mapspec="c2[i, j*] -> e2[i, j*]")
    def _elem_shape(c2: np.ndarray) -> tuple[int, ...]:
        return c2.shape

    @pipefunc_decorator(output_name="ct", mapspec="x[i] -> ct[i, j*]")
    def _tup(x: int) -> tuple[int, ...]:
        return tuple(range(x))

    r_types = Pipeline([_np1d, _np2d, _elem_shape, _tup]).map(
        {"x": [2, 0, 1]},
        parallel=False,
        storage="dict",
    )
    assert r_types["c1"].output.dtype == np.float64
    assert r_types["c2"].output.values.shape == (3, 2)
    assert r_types["e2"].output.to_list() == [[(2,), (2,)], [], [(2,)]]
    assert r_types["ct"].output.to_list() == [[0, 1], [], [0]]

    # Mixed producer outputs (both orderings)
    @pipefunc_decorator(output_name=("c", "n"), mapspec="x[i] -> c[i, j*], n[i]")
    def _mixed1(x: int) -> tuple[list[int], int]:
        return list(range(x)), x

    @pipefunc_decorator(output_name=("n2", "c2"), mapspec="x[i] -> n2[i], c2[i, j*]")
    def _mixed2(x: int) -> tuple[int, list[int]]:
        return x, list(range(x))

    r_mix = Pipeline([_mixed1, _mixed2]).map({"x": [2, 0, 1]}, parallel=False, storage="dict")
    assert r_mix["c"].output.to_list() == [[0, 1], [], [0]]
    assert r_mix["n"].output.tolist() == [2, 0, 1]
    assert r_mix["c2"].output.to_list() == [[0, 1], [], [0]]
    assert r_mix["n2"].output.tolist() == [2, 0, 1]

    # Multi-output producer + multi-output consumer + zip of two independent producers
    @pipefunc_decorator(output_name=("a", "b"), mapspec="x[i] -> a[i, j*], b[i, j*]")
    def _two(x: int) -> tuple[list[int], np.ndarray]:
        return list(range(x)), np.arange(x) * 10

    @pipefunc_decorator(output_name=("p", "q"), mapspec="a[i, j*], b[i, j*] -> p[i, j*], q[i, j*]")
    def _zip_two(a: int, b: int) -> tuple[int, int]:
        return a + b, b - a

    @pipefunc_decorator(output_name="b2", mapspec="x[i] -> b2[i, j*]")
    def _second_prod(x: int) -> list[int]:
        return [100] * x

    @pipefunc_decorator(output_name="z", mapspec="a[i, j*], b2[i, j*] -> z[i, j*]")
    def _zip_diff_prods(a: int, b2: int) -> int:
        return a + b2

    r_multi = Pipeline([_two, _zip_two, _second_prod, _zip_diff_prods]).map(
        {"x": [2, 0, 3]},
        run_folder=tmp_path / "multi",
        parallel=False,
        storage="file_array",
    )
    assert r_multi["p"].output.to_list() == [[0, 11], [], [0, 11, 22]]
    assert r_multi["q"].output.to_list() == [[0, 9], [], [0, 9, 18]]
    assert r_multi["z"].output.to_list() == [[100, 101], [], [100, 101, 102]]


@pytest.mark.parametrize("storage", ["dict", "file_array"])
def test_multi_parent_broadcast_reducers_and_rechunk(storage: str, tmp_path: Path) -> None:
    # Multi-parent + parent-subset join + multi-parent reducer
    @pipefunc_decorator(output_name="mp", mapspec="x[i], y[k] -> mp[i, k, j*]")
    def _mp(x: int, y: int) -> list[str]:
        return [f"{x}{y}{n}" for n in range(x + y)]

    @pipefunc_decorator(output_name="mp2", mapspec="mp[i, k, j*], meta[k] -> mp2[i, k, j*]")
    def _mp2(mp: str, meta: str) -> str:
        return f"{mp}-{meta}"

    @pipefunc_decorator(output_name="mr", mapspec="mp2[i, k, :] -> mr[i, k]")
    def _mr(mp2: np.ndarray) -> int:
        return len(mp2)

    r_mp = Pipeline([_mp, _mp2, _mr]).map(
        {"x": [0, 1], "y": [0, 2], "meta": ["A", "B"]},
        run_folder=tmp_path / f"mp_{storage}",
        parallel=False,
        storage=storage,
    )
    assert r_mp["mp2"].output.to_list() == [
        [[], ["020-B", "021-B"]],
        [["100-A"], ["120-B", "121-B", "122-B"]],
    ]
    assert r_mp["mr"].output.tolist() == [[0, 2], [1, 3]]

    # Trailing broadcast, w[i, m], w[i, :], o[i, j*, :], reducers on producer/consumer/broadcast
    @pipefunc_decorator(output_name="o", mapspec="chunks[i, j*], scale[k] -> o[i, j*, k]")
    def _scale(chunks: int, scale: int) -> int:
        return chunks * scale

    @pipefunc_decorator(output_name="q", mapspec="o[i, j*, :] -> q[i, j*]")
    def _red_trail(o: np.ndarray) -> int:
        return int(sum(o))

    @pipefunc_decorator(output_name="rk", mapspec="o[i, :, k] -> rk[i, k]")
    def _red_k(o: np.ndarray) -> int:
        return int(sum(o))

    @pipefunc_decorator(output_name="rall", mapspec="o[i, :, :] -> rall[i]")
    def _red_all(o: np.ndarray) -> tuple[int, ...]:
        return tuple(np.shape(o))

    @pipefunc_decorator(output_name="rc", mapspec="chunks[i, :] -> rc[i]")
    def _red_prod_rows(chunks: np.ndarray) -> int:
        return len(chunks)

    @pipefunc_decorator(output_name="wm", mapspec="chunks[i, j*], w[i, m] -> wm[i, j*, m]")
    def _parent_trail(chunks: int, w: int) -> int:
        return chunks * w

    @pipefunc_decorator(output_name="ws", mapspec="chunks[i, j*], w[i, :] -> ws[i, j*]")
    def _parent_slice(chunks: int, w: np.ndarray) -> int:
        return chunks * int(sum(w))

    # Re-chunk: reducer that is also a producer
    @pipefunc_decorator(output_name="t", mapspec="q[i, :] -> t[i, n*]")
    def _rechunk(q: np.ndarray) -> list[int]:
        return [int(v) for v in q for _ in range(2)]

    @pipefunc_decorator(output_name="u", mapspec="t[i, n*] -> u[i, n*]")
    def _neg(t: int) -> int:
        return -t

    p = Pipeline(
        [
            _split,
            _scale,
            _red_trail,
            _red_k,
            _red_all,
            _red_prod_rows,
            _parent_trail,
            _parent_slice,
            _rechunk,
            _neg,
        ],
    )
    w = np.array([[1, 10], [2, 20], [3, 30]])
    r = p.map(
        {"x": [2, 0, 1], "scale": [1, 10], "w": w},
        run_folder=tmp_path / f"bc_{storage}",
        parallel=False,
        storage=storage,
    )
    assert r["q"].output.to_list() == [[220, 231], [], [110]]
    assert r["rk"].output.tolist() == [[41, 410], [0, 0], [10, 100]]
    assert r["rall"].output.tolist() == [(2, 2), (0, 2), (1, 2)]
    assert r["rc"].output.tolist() == [2, 0, 1]
    assert r["wm"].output.to_list() == [[[20, 200], [21, 210]], [], [[30, 300]]]
    assert r["ws"].output.to_list() == [[220, 231], [], [330]]
    assert r["u"].output.to_list() == [[-220, -220, -231, -231], [], [-110, -110]]


def test_root_ragged_inputs_and_auto_subpipeline(tmp_path: Path) -> None:
    @pipefunc_decorator(output_name="y", mapspec="docs[i, j*] -> y[i, j*]")
    def _double(docs: int) -> int:
        return docs * 2

    @pipefunc_decorator(output_name="s", mapspec="y[i, :] -> s[i]")
    def _tot(y: np.ndarray) -> int:
        return int(sum(y))

    @pipefunc_decorator(output_name="whole")
    def _whole(docs: RaggedArray) -> list[Any]:
        return docs.to_list()

    p = Pipeline([_double, _tot, _whole])

    # Nested list, object ndarray, and RaggedArray
    obj_arr = np.empty(3, dtype=object)
    obj_arr[0], obj_arr[1], obj_arr[2] = [1, 2], [], [3]
    for docs_in in [[[1, 2], [], [3]], obj_arr, RaggedArray.from_nested([[1, 2], [], [3]])]:
        r = p.map({"docs": docs_in}, parallel=False, storage="dict")
        assert r["y"].output.to_list() == [[2, 4], [], [6]]
        assert r["s"].output.tolist() == [6, 0, 6]
        assert r["whole"].output == [[1, 2], [], [3]]

    # 2-parent nested root input
    @pipefunc_decorator(output_name="y2", mapspec="docs[i, k, j*] -> y2[i, k, j*]")
    def _double2(docs: int) -> int:
        return docs * 2

    r2 = Pipeline([_double2]).map(
        {"docs": [[[1, 2], []], [[3], [4, 5, 6]]]},
        run_folder=tmp_path / "root2",
        parallel=False,
        storage="file_array",
    )
    assert r2["y2"].output.parent_shape == (2, 2)
    assert r2["y2"].output.to_list() == [[[2, 4], []], [[6], [8, 10, 12]]]

    # auto_subpipeline with RaggedArray passed for an intermediate ragged array
    full = Pipeline([_split, _embed, _sum_row])
    sub_res = full.map(
        {"chunks": RaggedArray.from_nested([[1, 2], [], [3]])},
        auto_subpipeline=True,
        parallel=False,
        storage="dict",
    )
    assert sub_res["emb"].output.to_list() == [[1.5, 2.5], [], [3.5]]
    assert sub_res["s"].output.tolist() == [4.0, 0.0, 3.5]


def test_dynamic_parent_axis_upstream_cache_annotations_nested_and_slurm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Dynamic regular parent axis upstream
    p_dyn = Pipeline([_dynamic_docs, _split, _embed, _sum_row, _grand])
    for strategy in ["generation", "eager"]:
        r = p_dyn.map(
            {"n": 4},
            run_folder=tmp_path / f"dyn_{strategy}",
            parallel=False,
            storage="file_array",
            scheduling_strategy=strategy,  # type: ignore[arg-type]
        )
        assert r["emb"].output.to_list() == [
            [],
            [10.5],
            [20.5, 21.5],
            [30.5, 31.5, 32.5],
        ]
        assert r["grand"].output == (147.0, 4)

    # cache=True deduplicates repeated elements
    calls = 0

    @pipefunc_decorator(output_name="c", mapspec="x[i] -> c[i, j*]")
    def _dup_rows(x: int) -> list[int]:
        return [7] * x

    @pipefunc_decorator(output_name="e", mapspec="c[i, j*] -> e[i, j*]", cache=True)
    def _cached(c: int) -> int:
        nonlocal calls
        calls += 1
        return c * 2

    r_cache = Pipeline([_dup_rows, _cached]).map(
        {"x": [2, 3]},
        parallel=False,
        storage="dict",
    )
    assert r_cache["e"].output.to_list() == [[14, 14], [14, 14, 14]]
    assert calls == 1

    # Type annotations: whole-array consumers annotated RaggedArray on producer & consumer
    @pipefunc_decorator(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def _t_split(x: int) -> list[int]:
        return list(range(x))

    @pipefunc_decorator(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
    def _t_embed(chunks: int) -> float:
        return chunks + 0.5

    @pipefunc_decorator(output_name="wc")
    def _t_whole_c(chunks: RaggedArray) -> int:
        return len(chunks)

    @pipefunc_decorator(output_name="we")
    def _t_whole_e(emb: RaggedArray) -> int:
        return len(emb)

    @pipefunc_decorator(output_name="unidx", mapspec="x[i] -> unidx[i]")
    def _t_unindexed(x: int, emb: RaggedArray) -> int:
        return x + emb.size

    r_ann = Pipeline([_t_split, _t_embed, _t_whole_c, _t_whole_e, _t_unindexed]).map(
        {"x": [2, 0, 1]},
        parallel=False,
        storage="dict",
    )
    assert r_ann["wc"].output == 3
    assert r_ann["we"].output == 3
    assert r_ann["unidx"].output.tolist() == [5, 3, 4]

    # NestedPipeFunc of consumers with identical mapspecs
    @pipefunc_decorator(output_name="a", mapspec="chunks[i, j*] -> a[i, j*]")
    def _fa(chunks: int) -> int:
        return chunks + 1

    @pipefunc_decorator(output_name="b", mapspec="a[i, j*] -> b[i, j*]")
    def _fb(a: int) -> int:
        return a * 2

    nested = NestedPipeFunc([_fa, _fb])
    r_nest = Pipeline([_split, nested]).map({"x": [2, 0, 1]}, parallel=False, storage="dict")
    assert r_nest["a"].output.to_list() == [[21, 22], [], [11]]
    assert r_nest["b"].output.to_list() == [[42, 44], [], [22]]

    # Large ragged root input is skipped by _maybe_inputs_to_disk_for_slurm
    @pipefunc_decorator(
        output_name="y",
        mapspec="docs[i, j*] -> y[i, j*]",
        resources_scope="element",
    )
    def _first_len(docs: bytes) -> int:
        return len(docs)

    monkeypatch.setattr("pipefunc.map._run_info.is_slurm_executor", lambda _ex: True)
    big_docs = [[b"x" * 60_000, b"y" * 60_000], [b"z" * 10]]
    with ThreadPoolExecutor(max_workers=1) as ex:
        r_slurm = Pipeline([_first_len]).map(
            {"docs": big_docs},
            run_folder=tmp_path / "slurm",
            executor=ex,
            storage="file_array",
        )
    assert r_slurm["y"].output.to_list() == [[60_000, 60_000], [10]]
    loaded_ri = RunInfo.load(tmp_path / "slurm")
    assert isinstance(loaded_ri.inputs["docs"], RaggedArray)


def test_pydantic_nested_list_roots() -> None:
    pytest.importorskip("pydantic")

    @pipefunc_decorator(output_name="y", mapspec="docs[i, j*] -> y[i, j*]")
    def _strlen(docs: str) -> int:
        return len(docs)

    @pipefunc_decorator(output_name="s", mapspec="y[i, :] -> s[i]")
    def _tot(y: np.ndarray) -> int:
        return int(sum(y))

    p = Pipeline([_strlen, _tot])
    model_cls = p.pydantic_model()
    instance = model_cls(docs=[["a", "bb"], [], ["ccc"]])
    assert instance.docs == [["a", "bb"], [], ["ccc"]]
    assert model_cls.model_validate_json(instance.model_dump_json()) == instance

    res = p.map(instance, parallel=False, storage="dict")
    assert res["y"].output.to_list() == [[1, 2], [], [3]]
    assert res["s"].output.tolist() == [3, 0, 3]

    # Whole-array (RaggedArray) and reducer (np.ndarray) consumers must not override
    # the starred consumer's element annotation regardless of function order
    @pipefunc_decorator(output_name="whole")
    def _whole(docs: RaggedArray) -> int:
        return docs.size

    @pipefunc_decorator(output_name="cnt", mapspec="docs[i, :] -> cnt[i]")
    def _red(docs: np.ndarray) -> int:
        return len(docs)

    for funcs in (
        [_strlen, _whole],
        [_whole, _strlen],
        [_strlen, _red],
        [_red, _strlen],
    ):
        m_cls = Pipeline(list(funcs)).pydantic_model()  # type: ignore[arg-type]
        inst = m_cls(docs=[["a", "bb"], ["ccc"]])
        assert inst.docs == [["a", "bb"], ["ccc"]]


# ===========================================================================
# 4. Strict rejections & guards
# ===========================================================================


def test_pipeline_level_ragged_validation_rules() -> None:
    # Starred input from non-mapspec function, auto-internal_shape, or regular mapspec
    @pipefunc_decorator(output_name="out", mapspec="chunks[i, j*] -> out[i, j*]")
    def _cons(chunks: int) -> int:
        return chunks

    raw_prod = pipefunc_decorator(output_name="chunks")(lambda: [[1, 2], [3]])
    auto_prod = pipefunc_decorator(output_name="chunks", internal_shape=(2, 2))(
        lambda: np.zeros((2, 2)),
    )
    reg_prod = pipefunc_decorator(output_name="chunks", mapspec="x[i, j] -> chunks[i, j]")(
        lambda x: x,
    )
    for bad_prod in (raw_prod, auto_prod, reg_prod):
        with pytest.raises(ValueError, match="non-mapspec|inconsistent"):
            Pipeline([bad_prod, _cons])

    # Partial parent slices or full-array reductions via mapspec
    @pipefunc_decorator(output_name="s", mapspec="emb[:, :], y[k] -> s[k]")
    def _bad_red1(emb: Any, y: Any) -> int:
        return 1

    with pytest.raises(NotImplementedError, match="Partial parent slice"):
        Pipeline([_split, _embed, _bad_red1])

    @pipefunc_decorator(output_name="mp", mapspec="x[i], y[k] -> mp[i, k, j*]")
    def _mp(x: int, y: int) -> list[int]:
        return [x + y]

    @pipefunc_decorator(output_name="s", mapspec="mp[i, :, :] -> s[i]")
    def _bad_red2(mp: Any) -> int:
        return 1

    with pytest.raises(NotImplementedError, match="Partial parent slice"):
        Pipeline([_mp, _bad_red2])

    # Consumer with reduced ragged second input
    @pipefunc_decorator(output_name="other", mapspec="x[i] -> other[i, q*]")
    def _other(x: int) -> list[int]:
        return [0] * x

    @pipefunc_decorator(output_name="d", mapspec="chunks[i, j*], other[i, :] -> d[i, j*]")
    def _bad_combo(chunks: int, other: Any) -> int:
        return chunks + len(other)

    with pytest.raises(NotImplementedError, match="cannot combine a ragged mapped input"):
        Pipeline([_split, _other, _bad_combo])

    # Ragged root with trailing axes rejected on final run graph,
    # while valid out-of-order trailing-axis pipelines build and execute cleanly
    @pipefunc_decorator(output_name="y", mapspec="docs[i, j*, k] -> y[i, j*, k]")
    def _bad_root(docs: int) -> int:
        return docs

    with pytest.raises(NotImplementedError, match="trailing axes"):
        Pipeline([_bad_root]).map({"docs": [[1]]}, parallel=False, storage="dict")

    @pipefunc_decorator(output_name="o", mapspec="chunks[i, j*], scale[k] -> o[i, j*, k]")
    def _bcast(chunks: int, scale: int) -> int:
        return chunks * scale

    @pipefunc_decorator(output_name="q", mapspec="o[i, j*, :] -> q[i, j*]")
    def _red_t(o: np.ndarray) -> int:
        return int(sum(o))

    p_ooo = Pipeline([_red_t, _bcast, _split])
    r_ooo = p_ooo.map({"x": [2, 1], "scale": [1, 10]}, parallel=False, storage="dict")
    assert r_ooo["q"].output.to_list() == [[220, 231], [110]]

    # Callable map-scope resources on function with ragged input
    @pipefunc_decorator(
        output_name="e",
        mapspec="chunks[i, j*] -> e[i, j*]",
        resources=lambda _kw: Resources(cpus=1),
        resources_scope="map",
    )
    def _bad_res(chunks: int) -> int:
        return chunks

    with pytest.raises(NotImplementedError, match="Callable map-scope"):
        Pipeline([_split, _bad_res])

    # internal_shape on ragged producer or consumer
    @pipefunc_decorator(output_name="c", mapspec="x[i] -> c[i, j*]", internal_shape="?")
    def _bad_is_prod(x: int) -> list[int]:
        return [x]

    with pytest.raises(ValueError, match="internal_shape"):
        Pipeline([_bad_is_prod])

    @pipefunc_decorator(output_name="e", mapspec="chunks[i, j*] -> e[i, j*]", internal_shape=(2,))
    def _bad_is_cons(chunks: int) -> list[int]:
        return [chunks, chunks]

    with pytest.raises(ValueError, match="internal_shape"):
        Pipeline([_split, _bad_is_cons])

    # Plain j next to j* across two functions
    @pipefunc_decorator(output_name="bad", mapspec="chunks[i, j] -> bad[i, j]")
    def _plain_j(chunks: int) -> int:
        return chunks

    with pytest.raises(ValueError, match="inconsistent"):
        Pipeline([_split, _plain_j])


def test_runtime_guards_fixed_indices_internal_shapes_defaults_bounds_layouts_and_rows() -> None:
    p = Pipeline([_split, _embed, _sum_row])

    # fixed_indices rejected
    with pytest.raises(NotImplementedError, match="fixed_indices"):
        p.map({"x": [2, 1]}, fixed_indices={"i": 0}, parallel=False, storage="dict")

    # internal_shapes naming a ragged array rejected
    with pytest.raises(ValueError, match="internal_shapes"):
        p.map({"x": [2, 1]}, internal_shapes={"chunks": (3,)}, parallel=False, storage="dict")
    with pytest.raises(ValueError, match="internal_shapes"):
        p.map({"x": [2, 1]}, internal_shapes={"emb": "?"}, parallel=False, storage="dict")
    res_ok = p.map({"x": [2, 1]}, internal_shapes={"s": ()}, parallel=False, storage="dict")
    assert res_ok["s"].output.tolist() == [42.0, 10.5]

    # Ragged root from default or bound value rejected
    @pipefunc_decorator(output_name="y", mapspec="docs[i, j*] -> y[i, j*]")
    def _with_default(docs: Any = ((1, 2),)) -> int:
        return int(docs)

    with pytest.raises(NotImplementedError, match="defaults and bound values"):
        Pipeline([_with_default]).map({}, parallel=False, storage="dict")

    with pytest.raises(ValueError, match="bound arguments"):
        pipefunc_decorator(
            output_name="y",
            mapspec="docs[i, j*] -> y[i, j*]",
            bound={"docs": [[1]]},
        )(
            lambda docs: int(docs),
        )

    # Ragged inputs with different layouts in one consumer (same total & different total)
    @pipefunc_decorator(output_name="b", mapspec="y[i] -> b[i, j*]")
    def _split_y(y: int) -> list[int]:
        return list(range(y))

    @pipefunc_decorator(output_name="z", mapspec="chunks[i, j*], b[i, j*] -> z[i, j*]")
    def _zip_ab(chunks: int, b: int) -> int:
        return chunks + b

    p_zip = Pipeline([_split, _split_y, _zip_ab])
    with pytest.raises(
        ValueError,
        match=(
            r"Ragged inputs `chunks` and `b` of `z` do not share the same layout "
            r"\(length 2 != 1 at parent index 0\)\."
        ),
    ):
        p_zip.map({"x": [2, 1], "y": [1, 2]}, parallel=False, storage="dict")
    with pytest.raises(
        ValueError,
        match=(
            r"Ragged inputs `chunks` and `b` of `z` do not share the same layout "
            r"\(length 1 != 3 at parent index 1\)\."
        ),
    ):
        p_zip.map({"x": [2, 1], "y": [2, 3]}, parallel=False, storage="dict")
    with pytest.raises(
        ValueError,
        match=(
            r"Ragged inputs `chunks` and `b` of `z` do not share the same layout "
            r"\(`parent_shape` \(2,\) != \(3,\)\)\."
        ),
    ):
        p_zip.map({"x": [2, 1], "y": [1, 1, 1]}, parallel=False, storage="dict")

    @pipefunc_decorator(output_name="z2", mapspec="a[i, k, j*], b[i, k, j*] -> z2[i, k, j*]")
    def _zip_2d(a: int, b: int) -> int:
        return a + b

    with pytest.raises(
        ValueError,
        match=(
            r"Ragged inputs `a` and `b` of `z2` do not share the same layout "
            r"\(length 1 != 2 at parent index \(1, 0\)\)\."
        ),
    ):
        Pipeline([_zip_2d]).map(
            {
                "a": RaggedArray.from_nested([[[1, 2], [3]], [[4], [5, 6]]], parent_ndim=2),
                "b": RaggedArray.from_nested([[[1, 2], [3]], [[4, 5], [6]]], parent_ndim=2),
            },
            parallel=False,
            storage="dict",
        )

    # Parent-joined dimension mismatch
    p_join = Pipeline([_split, _join_meta])
    with pytest.raises(ValueError, match="Dimension mismatch"):
        p_join.map({"x": [2, 1], "meta": ["a", "b", "c"]}, parallel=False, storage="dict")

    # Multi-output producer rows of different lengths & disallowed row type in BOTH error modes
    @pipefunc_decorator(output_name=("a", "b"), mapspec="x[i] -> a[i, j*], b[i, j*]")
    def _bad_len(x: int) -> tuple[list[int], list[int]]:
        return [1] * x, [1] * (x + 1)

    @pipefunc_decorator(output_name="c", mapspec="x[i] -> c[i, j*]")
    def _bad_row(x: int) -> str:
        return f"row-{x}"

    for mode in ("raise", "continue"):
        with pytest.raises(ValueError, match="different lengths"):
            Pipeline([_bad_len]).map(
                {"x": [2]},
                parallel=False,
                storage="dict",
                error_handling=mode,
            )
        with pytest.raises(TypeError, match="list, tuple, or ndarray"):
            Pipeline([_bad_row]).map(
                {"x": [2]},
                parallel=False,
                storage="dict",
                error_handling=mode,
            )


def test_add_mapspec_axis_rejected_without_mutation() -> None:
    p = Pipeline([_split, _embed, _sum_row])
    before = list(p.mapspecs_as_strings)
    with pytest.raises(NotImplementedError, match="add_mapspec_axis"):
        p.add_mapspec_axis("x", axis="k")
    assert p.mapspecs_as_strings == before


def test_xarray_and_dataframe_guards(tmp_path: Path) -> None:
    pytest.importorskip("xarray")
    from pipefunc.map.xarray import load_xarray

    p = Pipeline([_split, _embed, _sum_row])
    rf = tmp_path / "ragged"
    res = p.map({"x": [2, 0, 1]}, run_folder=rf, parallel=False, storage="file_array")

    pattern = re.compile(r"xarray/dataframe conversion is not supported.*ragged")
    with pytest.raises(NotImplementedError, match=pattern):
        res.to_xarray()
    with pytest.raises(NotImplementedError, match=pattern):
        load_xarray_dataset(run_folder=rf)

    # Equal-length rows still rejected by load_xarray
    rf_eq = tmp_path / "equal_len"
    p.map({"x": [2, 2]}, run_folder=rf_eq, parallel=False, storage="file_array")
    with pytest.raises(NotImplementedError, match=pattern):
        load_xarray("emb", p.mapspecs(), {"x": [2, 2]}, run_folder=rf_eq)

    # return_results=False on annotated ragged consumer raises NotImplementedError (not KeyError)
    rf_empty = tmp_path / "no_results"
    empty_res = p.map(
        {"x": [2, 2]},
        run_folder=rf_empty,
        parallel=False,
        storage="file_array",
        return_results=False,
    )
    with pytest.raises(NotImplementedError, match=pattern):
        empty_res.to_xarray()

    pytest.importorskip("pandas")
    with pytest.raises(NotImplementedError, match=pattern):
        res.to_dataframe()
    with pytest.raises(NotImplementedError, match=pattern):
        empty_res.to_dataframe()
    with pytest.raises(NotImplementedError, match=pattern):
        load_dataframe(run_folder=rf)

    pytest.importorskip("polars")
    with pytest.raises(NotImplementedError, match=pattern):
        res.to_dataframe(backend="polars")
    with pytest.raises(NotImplementedError, match=pattern):
        load_dataframe(run_folder=rf, backend="polars")


def test_adaptive_create_learners_guard(tmp_path: Path) -> None:
    pytest.importorskip("adaptive")
    from pipefunc.map.adaptive import create_learners

    p = Pipeline([_split, _embed])
    with pytest.raises(NotImplementedError, match="create_learners"):
        create_learners(p, {"x": [2, 1]}, run_folder=tmp_path)


def test_dynamic_parent_join_dimension_mismatch_raises() -> None:
    @pipefunc_decorator(output_name="meta", mapspec="... -> meta[i]", internal_shape="?")
    def _make_meta(n: int) -> list[int]:
        return [10 * (k + 1) for k in range(n)]

    @pipefunc_decorator(output_name="out", mapspec="docs[i, j*], meta[i] -> out[i, j*]")
    def _join(docs: int, meta: int) -> int:
        return docs + meta

    p = Pipeline([_make_meta, _join])
    ok = p.map({"docs": [[1, 2], [3]], "n": 2}, parallel=False, storage="dict")
    assert ok["out"].output.to_list() == [[11, 12], [23]]

    # Too long (3 != 2) and too short (1 != 2) both raise ValueError
    with pytest.raises(ValueError, match="Dimension mismatch for `meta`"):
        p.map({"docs": [[1, 2], [3]], "n": 3}, parallel=False, storage="dict")
    with pytest.raises(ValueError, match="Dimension mismatch for `meta`"):
        p.map({"docs": [[1, 2], [3]], "n": 1}, parallel=False, storage="dict")


def test_mixed_dtype_producer_preserves_values_across_consumer_and_result() -> None:
    @pipefunc_decorator(output_name="c", mapspec="x[i] -> c[i, j*]")
    def _mixed(x: int) -> np.ndarray:
        return np.array([1]) if x == 0 else np.array(["a"])

    @pipefunc_decorator(output_name="t", mapspec="c[i, j*] -> t[i, j*]")
    def _kind(c: Any) -> str:
        return type(c).__name__

    @pipefunc_decorator(output_name="whole")
    def _whole(c: RaggedArray) -> list[Any]:
        return c.to_list()

    res = Pipeline([_mixed, _kind, _whole]).map({"x": [0, 1]}, parallel=False, storage="dict")
    assert res["c"].output.dtype == object
    assert res["c"].output.to_list() == [[1], ["a"]]
    assert res["whole"].output == [[1], ["a"]]
    assert res["t"].output[0][0] != "str"


def test_whole_array_auto_subpipeline_with_ragged_array_input() -> None:
    @pipefunc_decorator(output_name="whole")
    def _whole(chunks: RaggedArray) -> int:
        return chunks.size

    p_whole = Pipeline([_split, _whole])
    res = p_whole.map(
        {"chunks": RaggedArray.from_nested([[1, 2], [3]])},
        auto_subpipeline=True,
        parallel=False,
        storage="dict",
    )
    assert res["whole"].output == 3


@pipefunc_decorator(output_name="y")
def _inc_scalar(x: int) -> int:
    return x + 1


def test_multi_ragged_output_partial_picker_failure_continue_mode() -> None:
    @pipefunc_decorator(output_name=("a", "b"), mapspec="x[i] -> a[i, j*], b[i, j*]")
    def _partial_tuple(x: int) -> tuple[Any, ...]:
        if x == 1:
            return ([30, 40],)  # default picker succeeds for `a` (len 2), raises IndexError for `b`
        return ([10, 20], [1, 2])

    @pipefunc_decorator(output_name="ea", mapspec="a[i, j*] -> ea[i, j*]")
    def _ea(a: int) -> int:
        return a + 1

    @pipefunc_decorator(output_name="eb", mapspec="b[i, j*] -> eb[i, j*]")
    def _eb(b: int) -> int:
        return b + 1

    @pipefunc_decorator(output_name="sb", mapspec="eb[i, :] -> sb[i]")
    def _sb(eb: np.ndarray) -> int:
        return int(sum(eb))

    res = Pipeline([_partial_tuple, _ea, _eb, _sb]).map(
        {"x": [0, 1]},
        parallel=False,
        storage="dict",
        error_handling="continue",
    )
    assert res["a"].output[0].tolist() == [10, 20]
    assert res["b"].output[0].tolist() == [1, 2]
    assert res["a"].output.lengths.tolist() == [2, 1]
    assert res["b"].output.lengths.tolist() == [2, 1]
    assert isinstance(res["a"].output[1][0], ErrorSnapshot)
    assert isinstance(res["b"].output[1][0], ErrorSnapshot)
    assert isinstance(res["ea"].output[1][0], PropagatedErrorSnapshot)
    assert isinstance(res["eb"].output[1][0], PropagatedErrorSnapshot)
    assert isinstance(res["sb"].output[1], PropagatedErrorSnapshot)


def _legacy_pickle_dumps(obj: Any, protocol: int = pickle.HIGHEST_PROTOCOL) -> bytes:
    """Serialize `obj` with pre-change `ArraySpec` state (`[name, axes]`)."""

    class _LegacyPickler(pickle.Pickler):
        def reducer_override(self, item: object) -> Any:
            if isinstance(item, ArraySpec):
                state = [item.name, item.axes]
                if protocol < 2:
                    return (copyreg._reconstructor, (ArraySpec, object, None), state)  # type: ignore[attr-defined]
                return (copyreg.__newobj__, (ArraySpec,), state)  # type: ignore[attr-defined]
            return NotImplemented

    buf = io.BytesIO()
    _LegacyPickler(buf, protocol=protocol).dump(obj)
    return buf.getvalue()


def test_legacy_arrayspec_pickle_without_ragged_axis_slot() -> None:
    specs = [
        ArraySpec("x", ("i",)),
        ArraySpec("x", ("i", None)),
        ArraySpec("c", ("i", "j*")),
    ]
    for orig in specs:
        for proto in range(pickle.HIGHEST_PROTOCOL + 1):
            # 1. Pre-change ArraySpec state (`[name, axes]`) across all pickle protocols
            legacy = pickle.loads(_legacy_pickle_dumps(orig, protocol=proto))  # noqa: S301
            assert legacy == orig
            assert legacy.ragged_axis == orig.ragged_axis
            assert legacy.indices == orig.indices
            assert legacy.rank == orig.rank
            assert str(legacy) == str(orig)

            # 2. Current round-trip pickle (`[name, axes, _ragged_axis]`) across all protocols
            rt = pickle.loads(pickle.dumps(orig, protocol=proto))  # noqa: S301
            assert rt == orig
            assert rt.ragged_axis == orig.ragged_axis

        # 3. copy, deepcopy, and cloudpickle round-trips
        for copied in (
            copy.copy(orig),
            copy.deepcopy(orig),
            cloudpickle.loads(cloudpickle.dumps(orig)),
        ):
            assert copied == orig
            assert copied.ragged_axis == orig.ragged_axis

    # 4. Full pre-change non-ragged Pipeline pickle executes `.map()` cleanly
    p = Pipeline([(_inc_scalar, "x[i] -> y[i]")])
    for proto in (0, pickle.HIGHEST_PROTOCOL):
        restored = pickle.loads(_legacy_pickle_dumps(p, protocol=proto))  # noqa: S301
        res = restored.map({"x": [1, 2, 3]}, parallel=False, storage="dict")
        assert res["y"].output.tolist() == [2, 3, 4]


def test_non_ragged_multi_output_with_slice_preserved() -> None:
    @pipefunc_decorator(output_name=("a", "b"), mapspec="x[i] -> a[i], b[i, :]")
    def _pair(x: int) -> tuple[int, list[int]]:
        return x, [x, x + 1]

    p = Pipeline([_pair])
    res = p.map({"x": [1, 2, 3]}, parallel=False, storage="dict")
    assert res["a"].output.tolist() == [1, 2, 3]
    assert [row.tolist() if isinstance(row, np.ndarray) else row for row in res["b"].output] == [
        [1, 2],
        [2, 3],
        [3, 4],
    ]


def test_masked_array_rows_rejected_and_unmasked_normalized(tmp_path: Path) -> None:
    masked = np.ma.array([5, 99], mask=[False, True])
    unmasked = np.ma.array([5, 99], mask=[False, False])

    with pytest.raises(ValueError, match="Masked arrays with masked entries"):
        as_row(masked)
    with pytest.raises(ValueError, match="Masked arrays with masked entries"):
        RaggedArray.from_nested([masked])
    with pytest.raises(ValueError, match="Masked arrays with masked entries"):
        RaggedArray(masked, lengths=[2])
    with pytest.raises(ValueError, match="Masked arrays with masked entries"):
        RaggedArray([masked], lengths=[1])
    with pytest.raises(ValueError, match="Masked arrays with masked entries"):
        RaggedArray((masked,), lengths=[1])

    # Producer returning masked row must fail BEFORE writing to file_array storage
    @pipefunc_decorator(output_name="c", mapspec="x[i] -> c[i, j*]")
    def _bad_masked(x: int) -> np.ma.MaskedArray:
        return np.ma.array([x, 99], mask=[False, True])

    rf = tmp_path / "masked_clean"
    with pytest.raises(ValueError, match="Masked arrays with masked entries"):
        Pipeline([_bad_masked]).map(
            {"x": [1, 2]},
            run_folder=rf,
            parallel=False,
            storage="file_array",
        )
    assert not list((rf / "outputs" / "c").glob("*.pickle"))

    # Unmasked MaskedArray normalized to plain ndarray consistently everywhere
    ra_init = RaggedArray(unmasked, lengths=[2])
    assert type(ra_init.values) is np.ndarray
    ra_list_init = RaggedArray([unmasked], lengths=[1])
    assert type(ra_list_init.values) is np.ndarray
    assert ra_list_init.to_list() == [[[5, 99]]]
    ra_nested = RaggedArray.from_nested([unmasked, np.ma.array([7], mask=[False])])
    assert type(ra_nested.values) is np.ndarray
    assert ra_nested.to_list() == [[5, 99], [7]]

    @pipefunc_decorator(output_name="c", mapspec="x[i] -> c[i, j*]")
    def _good_masked(x: int) -> np.ma.MaskedArray:
        return np.ma.array([x, x + 1], mask=[False, False])

    @pipefunc_decorator(output_name="e", mapspec="c[i, j*] -> e[i, j*]")
    def _elem(c: int) -> int:
        assert not isinstance(c, np.ma.MaskedArray)
        assert c is not np.ma.masked
        return int(c) * 10

    @pipefunc_decorator(output_name="whole")
    def _whole(c: RaggedArray) -> tuple[bool, list[Any]]:
        return (type(c.values) is np.ndarray, c.to_list())

    rf_ok = tmp_path / "unmasked_ok"
    res = Pipeline([_good_masked, _elem, _whole]).map(
        {"x": [1, 5]},
        run_folder=rf_ok,
        parallel=False,
        storage="file_array",
    )
    assert type(res["c"].output.values) is np.ndarray
    assert res["c"].output.to_list() == [[1, 2], [5, 6]]
    assert res["e"].output.to_list() == [[10, 20], [50, 60]]
    assert res["whole"].output == (True, [[1, 2], [5, 6]])
    loaded = load_outputs("c", run_folder=rf_ok)
    assert type(loaded.values) is np.ndarray
    assert loaded == res["c"].output


def test_mixed_output_producer_followed_by_reducer() -> None:
    @pipefunc_decorator(output_name=("c", "n"), mapspec="x[i] -> c[i, j*], n[i]")
    def _prod(x: int) -> tuple[list[int], int]:
        return list(range(x)), x

    @pipefunc_decorator(output_name="s", mapspec="c[i, :], n[i] -> s[i]")
    def _reduce(c: np.ndarray, n: int) -> int:
        return int(np.asarray(c).sum()) + n * 100

    p = Pipeline([_prod, _reduce])
    res = p.map({"x": [0, 2, 3]}, parallel=False, storage="dict")
    assert res["c"].output.to_list() == [[], [0, 1], [0, 1, 2]]
    assert res["n"].output.tolist() == [0, 2, 3]
    assert res["s"].output.tolist() == [0, 201, 303]

    # Unmapped multi-output function with only one sliced consumer still autogenerates cleanly
    @pipefunc_decorator(output_name=("a", "b"))
    def _gen_pair(k: int) -> tuple[np.ndarray, np.ndarray]:
        return np.ones((k, 2), dtype=int), np.zeros((k, 2), dtype=int)

    @pipefunc_decorator(output_name="row_sum", mapspec="a[i, :] -> row_sum[i]")
    def _sum_a(a: np.ndarray) -> int:
        return int(np.asarray(a).sum())

    p_auto = Pipeline([_gen_pair, _sum_a])
    assert p_auto.mapspecs_as_strings == [
        "... -> a[i, unnamed_0], b[i, unnamed_0]",
        "a[i, :] -> row_sum[i]",
    ]
    res_auto = p_auto.map({"k": 2}, internal_shapes={"a": (2, 2)}, parallel=False, storage="dict")
    assert res_auto["row_sum"].output.tolist() == [2, 2]

    # Non-ragged placeholder axis numbering stays identical to main (unnamed_1, not unnamed_2)
    @pipefunc_decorator(output_name=("a", "b"), mapspec="x[i, j] -> a[i, j], b[i, j]")
    def _nr_pair(x: int) -> tuple[int, int]:
        return x, x + 1

    @pipefunc_decorator(output_name="s", mapspec="a[i, :], b[i, :] -> s[i]")
    def _nr_sum(a: np.ndarray, b: np.ndarray) -> int:
        return int(np.asarray(a).sum() + np.asarray(b).sum())

    @pipefunc_decorator(output_name="w")
    def _nr_w() -> np.ndarray:
        return np.ones((2, 2), dtype=int)

    @pipefunc_decorator(output_name="q", mapspec="w[k, :] -> q[k]")
    def _nr_q(w: np.ndarray) -> int:
        return int(np.asarray(w).sum())

    p_nr = Pipeline([_nr_pair, _nr_sum, _nr_w, _nr_q])
    assert "... -> w[k, unnamed_1]" in p_nr.mapspecs_as_strings


def test_subpipeline_normalizes_ragged_root_for_whole_array_and_rejects_reducer(
    tmp_path: Path,
) -> None:
    @pipefunc_decorator(output_name="e", mapspec="docs[i, j*] -> e[i, j*]")
    def _e(docs: int) -> int:
        return docs * 2

    @pipefunc_decorator(output_name="whole")
    def _whole(docs: RaggedArray, offset: int = 0) -> tuple[bool, list[Any], int]:
        return (isinstance(docs, RaggedArray), docs.to_list(), offset)

    p = Pipeline([_e, _whole])
    raw_inputs: dict[str, Any] = {"docs": [[1, 2], [], [3]], "offset": 5}
    res_list = p.map(raw_inputs, output_names="whole", parallel=False, storage="dict")
    assert res_list["whole"].output == (True, [[1, 2], [], [3]], 5)
    assert isinstance(raw_inputs["docs"], list)  # caller dict not mutated

    ra = RaggedArray.from_nested([[1, 2], [], [3]])
    res_ra = p.map({"docs": ra, "offset": 5}, output_names="whole", parallel=False, storage="dict")
    assert res_ra["whole"].output == (True, [[1, 2], [], [3]], 5)

    # Missing required (non-defaulted) ragged root still raises ValueError
    with pytest.raises(ValueError, match="would require"):
        p.map({"offset": 5}, output_names="whole", parallel=False, storage="dict")

    # Defaulted ragged root is rejected with NotImplementedError without invoking whole
    called_default_whole = False

    @pipefunc_decorator(output_name="whole_def")
    def _whole_default(offset: int, docs: Any = ((1, 2), (3,))) -> tuple[int, Any]:
        nonlocal called_default_whole
        called_default_whole = True
        return offset, docs

    p_def = Pipeline([_e, _whole_default])
    with pytest.raises(NotImplementedError, match="defaults and bound values"):
        p_def.map({"offset": 1}, output_names="whole_def", parallel=False, storage="dict")
    assert not called_default_whole

    # Explicitly supplying docs with output_names="whole_def" passes a RaggedArray
    res_def = p_def.map(
        {"offset": 1, "docs": [[1, 2], [3]]},
        output_names="whole_def",
        parallel=False,
        storage="dict",
    )
    assert called_default_whole
    assert isinstance(res_def["whole_def"].output[1], RaggedArray)
    assert res_def["whole_def"].output[1].to_list() == [[1, 2], [3]]

    # Resume works cleanly with output_names="whole"
    rf = tmp_path / "whole_resume"
    p.map(raw_inputs, output_names="whole", run_folder=rf, parallel=False, storage="file_array")
    res_resume = p.map(
        {"docs": ra, "offset": 5},
        output_names="whole",
        run_folder=rf,
        parallel=False,
        storage="file_array",
        resume=True,
    )
    assert res_resume["whole"].output == (True, [[1, 2], [], [3]], 5)

    # Reducer-only auto_subpipeline STILL raises NotImplementedError for both RaggedArray and list
    @pipefunc_decorator(output_name="s", mapspec="chunks[i, :] -> s[i]")
    def _red(chunks: np.ndarray) -> int:
        return int(sum(chunks))

    @pipefunc_decorator(output_name="t", mapspec="chunks[i, :] -> t[i, k*]")
    def _rechunk(chunks: np.ndarray) -> list[int]:
        return list(chunks)

    p_red = Pipeline([_split, _red])
    for bad_chunks in (RaggedArray.from_nested([[1, 2], [3]]), [[1, 2], [3]], [[1, 2], [3, 4]]):
        with pytest.raises(NotImplementedError, match="non-starred mapspec input"):
            p_red.map(
                {"chunks": bad_chunks},
                auto_subpipeline=True,
                parallel=False,
                storage="dict",
            )

    p_rechunk = Pipeline([_split, _rechunk])
    with pytest.raises(NotImplementedError, match="non-starred mapspec input"):
        p_rechunk.map(
            {"chunks": [[1, 2], [3]]},
            auto_subpipeline=True,
            parallel=False,
            storage="dict",
        )


def test_locally_bound_param_sharing_ragged_name_skipped() -> None:
    @pipefunc_decorator(output_name="c", mapspec="x[i] -> c[i, j*]")
    def _prod(x: int) -> list[int]:
        return list(range(x))

    @pipefunc_decorator(output_name="bound_scalar", bound={"c": 100})
    def _bound_scalar(c: int) -> int:
        return c + 1

    @pipefunc_decorator(
        output_name="bound_mapped",
        mapspec="z[i] -> bound_mapped[i]",
        bound={"c": 100},
        resources=lambda _kw: Resources(cpus=1),
        resources_scope="map",
    )
    def _bound_mapped(z: int, c: int) -> int:
        return z + c

    p = Pipeline([_prod, _bound_scalar, _bound_mapped])
    res = p.map({"x": [1, 2], "z": [10, 20]}, parallel=False, storage="dict")
    assert res["c"].output.to_list() == [[0], [0, 1]]
    assert res["bound_scalar"].output == 101
    assert res["bound_mapped"].output.tolist() == [110, 120]

    # Default ragged root with unrelated locally-bound function is STILL rejected
    @pipefunc_decorator(output_name="e2", mapspec="docs[i, j*] -> e2[i, j*]")
    def _default_root(docs: Any = ((1, 2),)) -> int:
        return int(docs)

    @pipefunc_decorator(output_name="b2", bound={"docs": 50})
    def _bound_other(docs: int) -> int:
        return docs

    with pytest.raises(NotImplementedError, match="defaults and bound values"):
        Pipeline([_default_root, _bound_other]).map({}, parallel=False, storage="dict")

    # Providing `docs` in inputs works cleanly while `_bound_other` keeps its bound scalar
    res2 = Pipeline([_default_root, _bound_other]).map(
        {"docs": [[1, 2], []]},
        parallel=False,
        storage="dict",
    )
    assert res2["e2"].output.to_list() == [[1, 2], []]
    assert res2["b2"].output == 50


def test_ragged_array_equality_structured_dtypes() -> None:
    dt_x = np.dtype([("x", "i4")])
    dt_y = np.dtype([("y", "i4")])
    a1 = RaggedArray(np.array([(1,), (2,)], dtype=dt_x), lengths=[2])
    a2 = RaggedArray(np.array([(1,), (2,)], dtype=dt_x), lengths=[2])
    a3 = RaggedArray(np.array([(1,), (3,)], dtype=dt_x), lengths=[2])
    b = RaggedArray(np.array([(1,), (2,)], dtype=dt_y), lengths=[2])

    assert a1 == a2
    assert a1 != a3
    assert a1 != b

    # Object-dtype RaggedArray holding np.void structured records
    obj_x1 = RaggedArray.from_nested([list(np.array([(1,)], dtype=dt_x))])
    obj_x2 = RaggedArray.from_nested([list(np.array([(1,)], dtype=dt_x))])
    obj_x3 = RaggedArray.from_nested([list(np.array([(2,)], dtype=dt_x))])
    obj_y = RaggedArray.from_nested([list(np.array([(1,)], dtype=dt_y))])
    assert obj_x1.values.dtype == object
    assert obj_x1 == obj_x2
    assert obj_x1 != obj_x3
    assert obj_x1 != obj_y


def test_starred_input_from_non_ragged_wildcard_mapspec_output_rejected() -> None:
    @pipefunc_decorator(output_name=("a", "b"), mapspec="x[i] -> a[i], b[i, :]")
    def _prod(x: int) -> tuple[int, Any]:
        return x, list(range(x))

    @pipefunc_decorator(output_name="y", mapspec="b[i, j*] -> y[i, j*]")
    def _cons(b: Any) -> int:
        return int(b) + 1

    with pytest.raises(ValueError, match="non-ragged output"):
        Pipeline([_prod, _cons])


def test_manual_mapspec_mutation_and_validate_refreshes_ragged_cache(tmp_path: Path) -> None:
    @pipefunc_decorator(output_name="c", mapspec="x[i] -> c[i]")
    def _f(x: int) -> list[int]:
        return list(range(x))

    old_folder = tmp_path / "old_rect"
    new_folder = tmp_path / "new_ragged"
    p = Pipeline([_f])
    assert not p._has_ragged_mapspecs
    p.map({"x": [2, 0, 1]}, run_folder=old_folder, parallel=False, storage="file_array")
    assert p.mapspecs_as_strings == ["x[i] -> c[i]"]

    p["c"].mapspec = MapSpec.from_string("x[i] -> c[i, j*]")
    p.validate()
    assert p._has_ragged_mapspecs
    assert p.mapspecs_as_strings == ["x[i] -> c[i, j*]"]

    res = p.map({"x": [2, 0, 1]}, run_folder=new_folder, parallel=False, storage="file_array")
    assert isinstance(res["c"].output, RaggedArray)
    assert res["c"].output.to_list() == [[0, 1], [], [0]]
    assert RunInfo.load(new_folder).mapspecs_as_strings == ["x[i] -> c[i, j*]"]
    loaded = load_outputs("c", run_folder=new_folder)
    assert isinstance(loaded, RaggedArray)
    assert loaded == res["c"].output

    with pytest.raises(ValueError, match="`MapSpec`s do not match"):
        p.map(
            {"x": [2, 0, 1]},
            run_folder=old_folder,
            resume=True,
            parallel=False,
            storage="file_array",
        )

    # Unmapped PipeFunc mutated to ragged mapspec also refreshes requires_mapping
    @pipefunc_decorator(output_name="c")
    def _unmapped(x: int) -> list[int]:
        return list(range(x))

    p_unmapped = Pipeline([_unmapped])
    assert p_unmapped.map({"x": 2}, parallel=False, storage="dict")["c"].output == [0, 1]
    assert not p_unmapped["c"].requires_mapping
    p_unmapped["c"].mapspec = MapSpec.from_string("x[i] -> c[i, j*]")
    p_unmapped.validate()
    assert p_unmapped["c"].requires_mapping
    res_unmapped = p_unmapped.map({"x": [2, 1]}, parallel=False, storage="dict")
    assert isinstance(res_unmapped["c"].output, RaggedArray)
    assert res_unmapped["c"].output.to_list() == [[0, 1], [0]]


def test_ragged_view_concurrent_thread_pool_elementwise() -> None:
    @pipefunc_decorator(output_name="c", mapspec="x[i] -> c[i, j*]")
    def _make_rows(x: int) -> list[int]:
        return [x] * 256

    @pipefunc_decorator(output_name="y", mapspec="c[i, j*] -> y[i, j*]")
    def _identity(c: int) -> int:
        return c

    p = Pipeline([_make_rows, _identity])
    x_vals = list(range(64))
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = p.map({"x": x_vals}, executor=ex, storage="dict")
    out = res["y"].output
    assert isinstance(out, RaggedArray)
    assert out.to_list() == [[v] * 256 for v in x_vals]


def test_ragged_array_subclass_rejected_for_reducer_only_auto_subpipeline() -> None:
    class _SubRagged(RaggedArray):
        pass

    @pipefunc_decorator(output_name="s", mapspec="chunks[i, :] -> s[i]")
    def _red(chunks: np.ndarray) -> int:
        return int(sum(chunks))

    p = Pipeline([_split, _red])
    with pytest.raises(NotImplementedError, match="non-starred mapspec input"):
        p.map(
            {"chunks": _SubRagged([1, 2, 3], lengths=[2, 1])},
            auto_subpipeline=True,
            parallel=False,
            storage="dict",
        )


def test_ragged_axis_renames_and_diagnostics() -> None:
    # Valid ragged-to-ragged rename across ArraySpec, MapSpec, PipeFunc, and Pipeline
    spec = ArraySpec("a", ("i", "j*"))
    assert spec.rename_axes({"j*": "token*"}).axes == ("i", "token*")
    ms = MapSpec.from_string("x[i] -> a[i, j*]")
    assert str(ms.rename_axes({"j*": "token*"})) == "x[i] -> a[i, token*]"

    @pipefunc_decorator(output_name="y", mapspec="x[i] -> y[i]")
    def _inc(x: int) -> int:
        return x + 1

    @pipefunc_decorator(output_name="c", mapspec="y[i] -> c[i, j*]")
    def _mk(y: int) -> list[int]:
        return list(range(y))

    @pipefunc_decorator(output_name="d", mapspec="c[i, j*] -> d[i, j*]")
    def _dbl(c: int) -> int:
        return c * 2

    _mk.update_mapspec_axes({"j*": "tok*"})
    assert str(_mk.mapspec) == "y[i] -> c[i, tok*]"
    _mk.update_mapspec_axes({"tok*": "j*"})

    # Kind-changing renames fail with suggested spelling on ArraySpec / MapSpec / PipeFunc
    with pytest.raises(ValueError, match=r"use 'token\*' instead"):
        spec.rename_axes({"j*": "token"})
    with pytest.raises(ValueError, match="use 'x' instead"):
        spec.rename_axes({"i": "x*"})
    with pytest.raises(ValueError, match=r"use 'token\*' instead"):
        ms.rename_axes({"j*": "token"})
    with pytest.raises(ValueError, match="use 'x' instead"):
        _mk.update_mapspec_axes({"i": "x*"})

    @pipefunc_decorator(output_name="total")
    def _whole(d: RaggedArray) -> int:
        return int(d.size)

    # Pipeline.update_mapspec_axes validates all functions before mutating any function
    p = Pipeline([_inc, _mk, _dbl, _whole])
    before = [f.mapspec for f in p.functions]
    with pytest.raises(ValueError, match=r"use 'token\*' instead"):
        p.update_mapspec_axes({"i": "row", "j*": "token"})
    assert [f.mapspec for f in p.functions] == before

    with pytest.raises(ValueError, match="use 'row' instead"):
        p.update_mapspec_axes({"i": "row*"})
    assert [f.mapspec for f in p.functions] == before

    with pytest.raises(
        ValueError,
        match=r"Ragged axis 'j\*' cannot also be used as regular axis 'j'",
    ):
        p.update_mapspec_axes({"i": "j"})
    assert [f.mapspec for f in p.functions] == before

    with pytest.raises(
        ValueError,
        match=r"Ragged axis 'x\*' cannot also be used as regular axis 'x'",
    ):
        p.update_mapspec_axes({"i": "x", "j*": "x*"})
    assert [f.mapspec for f in p.functions] == before

    # Valid pipeline axis rename works end-to-end
    p.update_mapspec_axes({"i": "row", "j*": "token*"})
    assert [str(f.mapspec) if f.mapspec is not None else None for f in p.functions] == [
        "x[row] -> y[row]",
        "y[row] -> c[row, token*]",
        "c[row, token*] -> d[row, token*]",
        None,
    ]
    res = p.map({"x": [1, 2]}, parallel=False, storage="dict")
    assert res["d"].output.to_list() == [[0, 2], [0, 2, 4]]
    assert res["total"].output == 5

    # Improved diagnostics: reduction hint, iterable hint, layout_changed_error hint
    with pytest.raises(NotImplementedError, match="use ':' on the ragged axis for reductions"):
        MapSpec.from_string("a[i, j*] -> b[i]")
    with pytest.raises(TypeError, match=r"convert iterables with list\(\.\.\.\)"):
        as_row(x for x in range(2))
