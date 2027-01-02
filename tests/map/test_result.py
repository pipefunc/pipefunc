import importlib.util
import warnings
from typing import Any

import numpy as np
import pytest

from pipefunc import Pipeline, pipefunc
from pipefunc.exceptions import ErrorSnapshot, PropagatedErrorSnapshot
from pipefunc.map._ragged import RaggedArray
from pipefunc.map._result import ResultDict

has_xarray = importlib.util.find_spec("xarray") is not None


class LongRepresentation:
    def __repr__(self) -> str:
        return "a" * 50_000


def test_truncating_result_dict_repr() -> None:
    result = ResultDict()
    assert repr(result) == "{}"
    result["a"] = LongRepresentation()  # type: ignore[assignment]
    with pytest.warns(UserWarning, match="ResultDict is too large to display completely"):
        text = repr(result)
    assert text.startswith(
        "{'a': aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    )


def test_xarray() -> None:
    result = ResultDict()
    with pytest.raises(ValueError, match="method can only be used when"):
        result.to_xarray()


@pytest.mark.parametrize(
    ("type_", "numpy_type"),
    [
        (int, np.int_),
        (float, np.float64),
        (bool, np.bool_),
        (np.int32, np.int32),
        (np.int64, np.int64),
        (np.float32, np.float32),
        (np.float64, np.float64),
        (list, object),
    ],
)
def test_type_cast(type_: type, numpy_type: type) -> None:
    @pipefunc(output_name="y", mapspec="x[int] -> y[int]")
    def double(x: type_) -> type_:  # type: ignore[valid-type]
        return x

    @pipefunc(output_name="other")
    def other() -> int:
        return 1

    pipeline = Pipeline([double, other])
    x: Any
    if numpy_type is np.bool_:
        x = [True, False, True]
    elif numpy_type is list:
        x = [[1, 2], [3, 4], [5, 6]]
    else:
        x = np.arange(10, dtype=numpy_type)
    result = pipeline.map({"x": x}, parallel=False, storage="dict")
    assert result["y"].output.dtype == object
    new = result.type_cast(inplace=False)
    assert result["y"].output.dtype == object
    assert new["y"].output.dtype == numpy_type
    assert new._pipeline is result._pipeline
    if has_xarray:
        ds = result.to_xarray(type_cast=True)
        assert ds["y"].dtype == numpy_type
        ds = result.to_xarray(type_cast=False)
        assert ds["y"].dtype == object
        # Check that the original result is not modified
        assert result["y"].output.dtype == object


def test_type_cast_with_incorrect_annotation() -> None:
    @pipefunc(output_name="y", mapspec="x[i] -> y[i]")
    def double(x: int) -> int:
        return (x,)  # type: ignore[return-value]

    pipeline = Pipeline([double])
    x = np.arange(10, dtype=np.int_)
    result = pipeline.map({"x": x}, parallel=False, storage="dict")
    assert result["y"].output.dtype == object
    with pytest.warns(UserWarning, match="Could not cast output 'y' to <class 'int'> due to error"):
        result = result.type_cast()
    assert result["y"].output.dtype == object


@pytest.mark.parametrize("bool_type", [bool, np.bool_])
@pytest.mark.parametrize("inplace", [False, True])
def test_type_cast_preserves_error_snapshots_bool(bool_type: type, inplace: bool) -> None:
    @pipefunc(output_name="y", mapspec="x[i] -> y[i]")
    def is_positive(x: int) -> bool_type:  # type: ignore[valid-type]
        if x == 0:
            msg = "zero"
            raise ValueError(msg)
        return bool_type(x > 0)

    @pipefunc(output_name="z", mapspec="y[i] -> z[i]")
    def invert(y: bool_type) -> bool_type:  # type: ignore[valid-type]
        return bool_type(not y)

    @pipefunc(output_name="ok", mapspec="x[i] -> ok[i]")
    def double(x: int) -> int:
        return x * 2

    pipeline = Pipeline([is_positive, invert, double])
    result = pipeline.map(
        {"x": [-1, 0, 1]},
        error_handling="continue",
        parallel=False,
        storage="dict",
    )

    if has_xarray and not inplace:
        with warnings.catch_warnings(record=True) as xr_caught:
            warnings.simplefilter("always")
            ds = result.to_xarray(type_cast=True)
        assert ds["y"].dtype == object
        assert ds["z"].dtype == object
        assert isinstance(ds["y"].values[1], ErrorSnapshot)
        assert isinstance(ds["z"].values[1], PropagatedErrorSnapshot)
        assert ds["ok"].dtype == np.int_
        assert len(xr_caught) == 2
        assert all("contains error snapshots" in str(w.message) for w in xr_caught)

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            df = result.to_dataframe(type_cast=True)
        assert isinstance(df["y"].iloc[1], ErrorSnapshot)
        assert isinstance(df["z"].iloc[1], PropagatedErrorSnapshot)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        casted = result.type_cast(inplace=inplace)

    messages = [str(w.message) for w in caught]
    assert len(messages) == 2
    assert any("'y'" in m and "contains error snapshots" in m for m in messages)
    assert any("'z'" in m and "contains error snapshots" in m for m in messages)

    assert casted["y"].output.dtype == object
    assert casted["z"].output.dtype == object
    assert isinstance(casted["y"].output[0], bool_type)
    assert not casted["y"].output[0]
    assert isinstance(casted["y"].output[1], ErrorSnapshot)
    assert isinstance(casted["y"].output[2], bool_type)
    assert casted["y"].output[2]
    assert isinstance(casted["z"].output[0], bool_type)
    assert casted["z"].output[0]
    assert isinstance(casted["z"].output[1], PropagatedErrorSnapshot)
    assert isinstance(casted["z"].output[2], bool_type)
    assert not casted["z"].output[2]
    assert casted["ok"].output.dtype == np.int_
    if not inplace:
        assert result["ok"].output.dtype == object


@pytest.mark.parametrize("num_type", [int, float])
def test_type_cast_preserves_error_snapshots_numeric(num_type: type) -> None:
    @pipefunc(output_name="y", mapspec="x[i] -> y[i]")
    def reciprocal(x: int) -> num_type:  # type: ignore[valid-type]
        if x == 0:
            msg = "zero"
            raise ValueError(msg)
        return num_type(10 // x)

    pipeline = Pipeline([reciprocal])
    result = pipeline.map(
        {"x": [-1, 0, 1]},
        error_handling="continue",
        parallel=False,
        storage="dict",
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        casted = result.type_cast(inplace=False)

    assert len(caught) == 1
    msg = str(caught[0].message)
    assert "contains error snapshots" in msg
    assert "incorrect type annotation" not in msg
    assert casted["y"].output.dtype == object
    assert isinstance(casted["y"].output[1], ErrorSnapshot)


def test_type_cast_preserves_error_snapshots_2d_and_ragged() -> None:
    @pipefunc(output_name="flag", mapspec="a[i], b[j] -> flag[i, j]")
    def check_2d(a: int, b: int) -> bool:
        if a == b:
            msg = "equal"
            raise ValueError(msg)
        return a > b

    p2d = Pipeline([check_2d])
    r2d = p2d.map(
        {"a": [0, 1], "b": [0, 2]},
        error_handling="continue",
        parallel=False,
        storage="dict",
    )
    with pytest.warns(UserWarning, match="contains error snapshots"):
        c2d = r2d.type_cast(inplace=False)
    assert c2d["flag"].output.dtype == object
    assert isinstance(c2d["flag"].output[0, 0], ErrorSnapshot)
    assert c2d["flag"].output[0, 1] is False
    assert c2d["flag"].output[1, 0] is True
    assert c2d["flag"].output[1, 1] is False

    @pipefunc(output_name="c", mapspec="x[i] -> c[i, j*]")
    def split(x: int) -> list[int]:
        return [0, x]

    @pipefunc(output_name="ok", mapspec="c[i, j*] -> ok[i, j*]")
    def check_ragged(c: int) -> bool:
        if c == 0:
            msg = "zero"
            raise ValueError(msg)
        return c > 0

    pr = Pipeline([split, check_ragged])
    rr = pr.map(
        {"x": [-1, 1]},
        error_handling="continue",
        parallel=False,
        storage="dict",
    )
    with pytest.warns(UserWarning, match="contains error snapshots"):
        cr = rr.type_cast(inplace=False)
    assert isinstance(cr["ok"].output, RaggedArray)
    assert cr["ok"].output.dtype == object
    assert isinstance(cr["ok"].output.values[0], ErrorSnapshot)
    assert cr["ok"].output.values[1] is False
    assert isinstance(cr["ok"].output.values[2], ErrorSnapshot)
    assert cr["ok"].output.values[3] is True
