"""Tests for the _mask_fixed_axes function."""

import numpy as np
import pytest

from pipefunc import Pipeline, pipefunc
from pipefunc.map._mapspec import ArraySpec, MapSpec
from pipefunc.map._run import _mask_fixed_axes


def test_no_fixed_indices() -> None:
    mapspec = MapSpec((ArraySpec("a", ("i",)),), (ArraySpec("b", ("i",)),))
    shape = (5,)
    shape_mask = (True,)
    result = _mask_fixed_axes(None, mapspec, shape, shape_mask)  # type: ignore[arg-type]
    assert result is None


def test_fixed_index_resolved_shape() -> None:
    mapspec = MapSpec((ArraySpec("a", ("i",)),), (ArraySpec("b", ("i",)),))
    shape = (5,)
    shape_mask = (True,)
    fixed_indices = {"i": 2}
    result = _mask_fixed_axes(fixed_indices, mapspec, shape, shape_mask)  # type: ignore[arg-type]
    assert isinstance(result, np.flatiter)
    assert list(result) == [False, False, True, False, False]


def test_fixed_slice_resolved_shape() -> None:
    mapspec = MapSpec((ArraySpec("a", ("i",)),), (ArraySpec("b", ("i",)),))
    shape = (5,)
    shape_mask = (True,)
    fixed_indices = {"i": slice(1, 4)}
    result = _mask_fixed_axes(fixed_indices, mapspec, shape, shape_mask)  # type: ignore[arg-type]
    assert isinstance(result, np.flatiter)
    assert list(result) == [False, True, True, True, False]


def test_fixed_index_unresolved_shape_allowed() -> None:
    mapspec = MapSpec((ArraySpec("a", ("i", "j")),), (ArraySpec("b", ("i", "j")),))
    shape = (5, "?")
    shape_mask = (True, False)
    fixed_indices = {"i": 2}  # Fixed index on a resolved dimension
    result = _mask_fixed_axes(fixed_indices, mapspec, shape, shape_mask)  # type: ignore[arg-type]
    assert isinstance(result, np.flatiter)
    # Expecting a flat array of [False, False, True, False, False]
    # The exact output will depend on how you handle unresolved shapes later,
    # but the function should not raise an error.


def test_fixed_index_unresolved_shape_not_allowed() -> None:
    mapspec = MapSpec((ArraySpec("a", ("i", "j")),), (ArraySpec("b", ("i", "j")),))
    shape = (5, "?")
    shape_mask = (False, True)
    fixed_indices = {"j": 3}  # Fixed index on an unresolved dimension
    with pytest.raises(
        ValueError,
        match="Cannot mask fixed axes when unresolved dimensions are present in the external shape",
    ):
        _mask_fixed_axes(fixed_indices, mapspec, shape, shape_mask)  # type: ignore[arg-type]


def test_unresolved_shape_no_fixed_indices_allowed() -> None:
    mapspec = MapSpec((ArraySpec("a", ("i", "j")),), (ArraySpec("b", ("i", "j")),))
    shape = (5, "?")
    shape_mask = (True, False)
    result = _mask_fixed_axes(None, mapspec, shape, shape_mask)  # type: ignore[arg-type]
    assert result is None  # Should be None when no fixed_indices


def test_multiple_fixed_indices_resolved_shape() -> None:
    mapspec = MapSpec((ArraySpec("a", ("i", "j")),), (ArraySpec("b", ("i", "j")),))
    shape = (5, 10)
    shape_mask = (True, True)
    fixed_indices = {"i": 2, "j": 4}
    result = _mask_fixed_axes(fixed_indices, mapspec, shape, shape_mask)  # type: ignore[arg-type]
    assert isinstance(result, np.flatiter)
    expected = [False] * 50
    expected[2 * 10 + 4] = True  # Index (2, 4) in a (5, 10) array
    assert list(result) == expected


def test_mixed_fixed_indices_and_slice_resolved_shape() -> None:
    mapspec = MapSpec((ArraySpec("a", ("i", "j")),), (ArraySpec("b", ("i", "j")),))
    shape = (5, 10)
    shape_mask = (True, True)
    fixed_indices = {"i": slice(1, 3), "j": 4}
    result = _mask_fixed_axes(fixed_indices, mapspec, shape, shape_mask)  # type: ignore[arg-type]
    assert isinstance(result, np.flatiter)
    expected = [False] * 50
    expected[1 * 10 + 4] = True  # Index (1, 4) in a (5, 10) array
    expected[2 * 10 + 4] = True  # Index (2, 4) in a (5, 10) array
    assert list(result) == expected


def test_fixed_index_with_internal_shape() -> None:
    mapspec = MapSpec((ArraySpec("a", ("i", None)),), (ArraySpec("b", ("i",)),))
    shape = (5, "?")
    shape_mask = (True, False)
    fixed_indices = {"i": 2}
    result = _mask_fixed_axes(fixed_indices, mapspec, shape, shape_mask)  # type: ignore[arg-type]
    assert isinstance(result, np.flatiter)
    assert list(result) == [False, False, True, False, False]


def test_fixed_index_none_slice_resolved_shape() -> None:
    mapspec = MapSpec((ArraySpec("a", ("i", "j")),), (ArraySpec("b", ("i", "j")),))
    shape = (5, 10)
    shape_mask = (True, True)
    fixed_indices = {"i": 2, "j": slice(None)}  # Explicit slice(None)
    result = _mask_fixed_axes(fixed_indices, mapspec, shape, shape_mask)  # type: ignore[arg-type]
    assert isinstance(result, np.flatiter)
    expected = [False] * 50
    for j in range(10):
        expected[2 * 10 + j] = True  # All j indices are True when i is 2
    assert list(result) == expected


def test_fixed_index_with_2d_internal_shape() -> None:
    mapspec = MapSpec((ArraySpec("a", ("i", None, None)),), (ArraySpec("b", ("i",)),))
    shape = (5, "?", "?")
    shape_mask = (True, False, False)
    fixed_indices = {"i": 2}
    result = _mask_fixed_axes(fixed_indices, mapspec, shape, shape_mask)  # type: ignore[arg-type]
    assert isinstance(result, np.flatiter)
    assert list(result) == [False, False, True, False, False]


def test_fixed_indices_with_leading_and_interior_slices() -> None:
    @pipefunc(output_name="b", mapspec="a[:, j] -> b[j]")
    def col_sum(a: np.ndarray) -> float:
        return float(np.sum(a))

    p_lead = Pipeline([col_sum])
    a = np.arange(10, dtype=float).reshape(2, 5)
    res = p_lead.map({"a": a}, fixed_indices={"j": 3}, parallel=False, storage="dict")
    assert res["b"].output.tolist() == [None, None, None, float(a[:, 3].sum()), None]

    # Axis 0 has length 10 while axis 1 ("j") has length 5; j=5 must raise IndexError
    a_tall = np.arange(50, dtype=float).reshape(10, 5)
    with pytest.raises(IndexError, match="out of bounds"):
        p_lead.map({"a": a_tall}, fixed_indices={"j": 5}, parallel=False, storage="dict")

    @pipefunc(output_name="b", mapspec="a[i, :, j] -> b[i, j]")
    def mid_sum(a: np.ndarray) -> float:
        return float(np.sum(a))

    p_mid = Pipeline([mid_sum])
    a3 = np.arange(24, dtype=float).reshape(2, 3, 4)
    res_mid = p_mid.map({"a": a3}, fixed_indices={"j": 3}, parallel=False, storage="dict")
    assert res_mid["b"].output[:, 3].tolist() == a3[:, :, 3].sum(axis=1).tolist()
    assert all(x is None for x in res_mid["b"].output[:, :3].flat)

    # Partial reduction with interior slice: only axis "i" is reduced by f2, not "k"
    @pipefunc(output_name="b", mapspec="a[i, :, k] -> b[i, k]")
    def f1(a: np.ndarray) -> float:
        return float(np.sum(a))

    @pipefunc(output_name="c", mapspec="a[:, :, k] -> c[k]")
    def f2(a: np.ndarray) -> float:
        return float(np.sum(a))

    p_part = Pipeline([f1, f2])
    res_part = p_part.map({"a": a3}, fixed_indices={"k": 3}, parallel=False, storage="dict")
    assert res_part["c"].output[3] == float(a3[:, :, 3].sum())
    with pytest.raises(ValueError, match="Axis `i` in `a` is reduced"):
        p_part.map({"a": a3}, fixed_indices={"i": 0}, parallel=False, storage="dict")

    # Full reduction of a leading-sliced input rejects fixing its named axis
    @pipefunc(output_name="total")
    def full_sum(a: np.ndarray) -> float:
        return float(np.sum(a))

    p_full = Pipeline([col_sum, full_sum])
    with pytest.raises(ValueError, match="Axis `j` in `a` is reduced"):
        p_full.map({"a": a}, fixed_indices={"j": 0}, parallel=False, storage="dict")

    @pipefunc(output_name="c", mapspec="a[:], b[i] -> c[i]")
    def add_all(a: np.ndarray, b: float) -> float:
        return float(np.sum(a)) + b

    p_all = Pipeline([add_all])
    res_all = p_all.map(
        {"a": np.array([1.0, 2.0, 3.0]), "b": [10.0, 20.0]},
        fixed_indices={"i": 1},
        parallel=False,
        storage="dict",
    )
    assert res_all["c"].output.tolist() == [None, 26.0]
