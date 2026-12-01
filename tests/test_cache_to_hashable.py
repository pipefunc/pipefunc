import array
import importlib.util
import os
import subprocess
import sys
from collections import Counter, OrderedDict, defaultdict, deque
from typing import Any

import numpy as np
import pytest

from pipefunc.cache import _HASH_MARKER, UnhashableError, _cloudpickle_key, _pickle_key, to_hashable

has_pandas = importlib.util.find_spec("pandas") is not None
has_polars = importlib.util.find_spec("polars") is not None

M = _HASH_MARKER


def _dtype_key(dtype: Any) -> tuple[str, str]:
    return type(dtype).__qualname__, repr(dtype)


def _strict_key(obj: Any) -> Any:
    key = to_hashable(obj, fallback_to_pickle=False)
    assert isinstance(hash(key), int)
    assert _pickle_key(key)
    return key


@pytest.mark.parametrize(
    ("obj", "expected"),
    [
        ({1: "a", 2: "b"}, (M, dict, ((1, "a"), (2, "b")))),
        (OrderedDict([(1, "a"), (2, "b")]), (M, OrderedDict, ((1, "a"), (2, "b")))),
        (
            defaultdict(int, {1: "a", 2: "b"}),  # type: ignore[arg-type]
            (M, defaultdict, (int, ((1, "a"), (2, "b")))),
        ),
        (Counter({1: 2, 3: 4}), (M, Counter, ((1, 2), (3, 4)))),
        ({1, 2, 3}, (M, set, (1, 2, 3))),
        (frozenset([1, 2, 3]), frozenset([1, 2, 3])),
        ([1, 2, 3], (M, list, (1, 2, 3))),
        ((1, 2, 3), (1, 2, 3)),
        (deque([1, 2, 3], maxlen=5), (M, deque, (5, (1, 2, 3)))),
        (array.array("i", [1, 2, 3]), (M, array.array, ("i", (1, 2, 3)))),
    ],
)
def test_to_hashable_basic_types(obj: Any, expected: Any) -> None:
    assert to_hashable(obj) == expected


def test_to_hashable_numpy_array() -> None:
    arr = np.array([[1, 2], [3, 4]])
    result = to_hashable(arr)
    assert isinstance(result, tuple)
    assert result[1] == np.ndarray
    # (shape, dtype, flattened array)
    assert result[2][0] == (2, 2)  # type: ignore[index]
    assert result[2][1] == "<i8"  # type: ignore[index]
    assert result[2][2] == (1, 2, 3, 4)  # type: ignore[index]


@pytest.mark.skipif(not has_pandas, reason="pandas not installed")
def test_to_hashable_pandas_series() -> None:
    import pandas as pd

    series = pd.Series([1, 2, 3], name="test")
    result = to_hashable(series)
    assert isinstance(result, tuple)
    assert result[0] == M
    assert result[1] == pd.Series
    assert result[2] == (  # type: ignore[index]
        "test",
        _dtype_key(series.dtype),
        ("Index", None, _dtype_key(series.index.dtype), (0, 1, 2)),
        (1, 2, 3),
    )


@pytest.mark.skipif(not has_pandas, reason="pandas not installed")
def test_to_hashable_pandas_dataframe() -> None:
    import pandas as pd

    df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
    result = to_hashable(df)
    assert isinstance(result, tuple)
    assert result[0] == M
    assert result[1] == pd.DataFrame
    assert result[2] == (
        ("Index", None, _dtype_key(df.index.dtype), (0, 1)),
        ("Index", None, _dtype_key(df.columns.dtype), ("A", "B")),
        ((_dtype_key(df["A"].dtype), (1, 2)), (_dtype_key(df["B"].dtype), (3, 4))),
    )


@pytest.mark.skipif(not has_polars, reason="polars not installed")
def test_to_hashable_polars_dataframe() -> None:
    import polars as pl

    df = pl.DataFrame({"A": [1, 2], "B": [3, 4]})
    result = to_hashable(df)
    assert isinstance(result, tuple)
    assert result[0] == M
    assert result[1] == pl.DataFrame
    assert result[2] == (("A", "Int64", (M, list, (1, 2))), ("B", "Int64", (M, list, (3, 4))))


@pytest.mark.skipif(not has_polars, reason="polars not installed")
def test_to_hashable_polars_series() -> None:
    import polars as pl

    series = pl.Series("test", [1, 2, 3])
    result = to_hashable(series)
    assert isinstance(result, tuple)
    assert result[0] == M
    assert result[1] == pl.Series
    assert result[2][0] == "test"
    # Check that dtype is included in the hash (second element)
    assert result[2][1] == str(series.dtype)
    assert result[2][2] == (M, list, (1, 2, 3))


@pytest.mark.skipif(not has_polars, reason="polars not installed")
def test_to_hashable_polars_series_different_dtypes() -> None:
    """Test that Series with same values but different dtypes hash differently."""
    import polars as pl

    series_int64 = pl.Series("test", [1, 2, 3], dtype=pl.Int64)
    series_int32 = pl.Series("test", [1, 2, 3], dtype=pl.Int32)

    result_int64 = to_hashable(series_int64)
    result_int32 = to_hashable(series_int32)

    # The hashes should be different due to different dtypes
    assert result_int64 != result_int32

    # Verify dtype is included in hash
    assert result_int64[2][1] == "Int64"
    assert result_int32[2][1] == "Int32"


@pytest.mark.skipif(not has_polars, reason="polars not installed")
def test_to_hashable_polars_series_with_nulls() -> None:
    """Test that Series with null values can be hashed."""
    import polars as pl

    series = pl.Series("test", [1, None, 3])
    result = to_hashable(series)
    assert isinstance(result, tuple)
    assert result[0] == M
    assert result[1] == pl.Series
    assert result[2][0] == "test"
    assert result[2][1] == str(series.dtype)
    assert result[2][2] == (M, list, (1, None, 3))


@pytest.mark.skipif(not has_pandas, reason="pandas not installed")
@pytest.mark.parametrize("kind", ["index", "series", "dataframe"])
def test_to_hashable_pandas_index_labels(kind: str) -> None:
    import pandas as pd

    def make(index: Any) -> Any:
        if kind == "series":
            return pd.Series([1, 2], index=index)
        if kind == "dataframe":
            return pd.DataFrame({"x": [1, 2]}, index=index)
        return index

    obj = make(pd.Index([1, 1], name="a"))
    key = _strict_key(obj)
    assert key == _strict_key(obj.copy())
    assert key != _strict_key(make(pd.Index([1, 2], name="a")))
    assert key != _strict_key(make(pd.Index([1, 1], name="b")))


@pytest.mark.skipif(not has_pandas, reason="pandas not installed")
def test_to_hashable_pandas_multiindex() -> None:
    import pandas as pd

    idx = pd.MultiIndex.from_tuples([("x", 1), ("y", 2)], names=[1, 0])
    key = _strict_key(idx)
    assert key == _strict_key(idx.copy())
    assert key != _strict_key(idx.set_names([0, 1]))
    assert key != _strict_key(idx[::-1])
    empty_int = pd.MultiIndex.from_arrays([np.array([], dtype="int64"), []], names=[1, 0])
    empty_float = pd.MultiIndex.from_arrays([np.array([], dtype="float64"), []], names=[1, 0])
    assert _strict_key(empty_int) != _strict_key(empty_float)


@pytest.mark.skipif(not has_pandas, reason="pandas not installed")
def test_to_hashable_pandas_nullable_values() -> None:
    import pandas as pd

    assert _strict_key(pd.NA) == (M, "pandas.NA")
    assert _strict_key([1, pd.NA]) != _strict_key([1, 2])
    series = pd.Series([1, pd.NA], dtype="Int64", name=pd.NA)
    assert _strict_key(series) == _strict_key(series.copy())
    assert _strict_key(series) != _strict_key(series.fillna(2))
    missing_index = pd.Index([pd.NA], dtype="Int64")
    assert _strict_key(missing_index) != _strict_key(pd.Index([2], dtype="Int64"))
    mapping = {1: "one", pd.NA: "missing"}
    assert _strict_key(mapping) == _strict_key(dict(reversed(list(mapping.items()))))
    assert _strict_key(mapping) != _strict_key({1: "one", "missing": "missing"})


@pytest.mark.skipif(not has_pandas, reason="pandas not installed")
def test_to_hashable_pandas_categorical_dtype() -> None:
    import pandas as pd

    categories = list(range(50))
    series = pd.Series(pd.Categorical([0], categories=categories))
    for other in (
        series.cat.rename_categories([*categories[:25], 100, *categories[26:]]),
        series.cat.reorder_categories(categories[::-1]),
        series.cat.as_ordered(),
    ):
        assert _strict_key(series) != _strict_key(other)


@pytest.mark.skipif(not has_pandas, reason="pandas not installed")
def test_to_hashable_pandas_column_metadata() -> None:
    import pandas as pd

    df = pd.DataFrame([[1, 2]], columns=["x", "x"])
    assert _strict_key(df) != _strict_key(df.iloc[:, ::-1])
    assert _strict_key(df) != _strict_key(df.iloc[:, 1:])
    distinct = df.set_axis(["x", "y"], axis=1)
    assert _strict_key(distinct) != _strict_key(distinct.iloc[:, ::-1])
    assert _strict_key(df) != _strict_key(df.rename_axis("columns", axis=1))
    dates = pd.Series(pd.date_range("2020-01-01", periods=1, tz="UTC"))
    assert _strict_key(dates) != _strict_key(dates.dt.tz_convert("Europe/Paris"))


@pytest.mark.skipif(not has_polars, reason="polars not installed")
@pytest.mark.parametrize("as_frame", [False, True])
def test_to_hashable_polars_schema(as_frame: bool) -> None:
    import polars as pl

    def key(dtype: Any, values: list) -> Any:
        series = pl.Series("x", values, dtype=dtype)
        return _strict_key(series.to_frame() if as_frame else series)

    categories = [str(i) for i in range(50)]
    for lhs, rhs, values in (
        (pl.Int32, pl.Int64, []),
        (pl.Int32, pl.Int64, [1, None]),
        (pl.Enum(categories), pl.Enum([*categories[:25], "other", *categories[26:]]), ["0"]),
        (pl.Datetime("us", "UTC"), pl.Datetime("us", "Europe/Paris"), [None]),
        (pl.Decimal(10, 2), pl.Decimal(12, 2), [None]),
    ):
        assert key(lhs, values) != key(rhs, values)


@pytest.mark.skipif(not has_polars, reason="polars not installed")
def test_to_hashable_polars_column_order() -> None:
    import polars as pl

    df = pl.DataFrame({"a": [1], "b": [2]})
    assert _strict_key(df) != _strict_key(df.select("b", "a"))


@pytest.mark.parametrize("library", ["pandas", "polars", "numpy"])
def test_to_hashable_object_values_without_pickle(library: str) -> None:
    class Unsupported:
        __hash__ = None  # type: ignore[assignment]

    def containers(value: Any) -> tuple:
        if library == "pandas":
            pd = pytest.importorskip("pandas")
            series = pd.Series([value], dtype=object)
            return series, series.to_frame()
        if library == "polars":
            pl = pytest.importorskip("polars")
            series = pl.Series("x", [value], dtype=pl.Object)
            return series, series.to_frame()
        return np.array([value], dtype=object), np.array([(value,)], dtype=[("x", object)])

    for obj in containers({"x": [1, 2]}):
        _strict_key(obj)
    for obj in containers(Unsupported()):
        with pytest.raises(UnhashableError):
            to_hashable(obj, fallback_to_pickle=False)


@pytest.mark.parametrize("kind", [dict, defaultdict, Counter, set])
def test_to_hashable_mixed_collections(kind: type) -> None:
    nan = float("nan")
    keys = [None, False, 1.5, complex(1, nan), "a", b"b", (1, "a"), ("a", 1), frozenset({1}), nan]
    items = list(zip(keys, range(len(keys))))

    def make(reverse: bool) -> Any:
        if kind is set:
            return set(keys[::-1] if reverse else keys)
        mapping = dict(items[::-1] if reverse else items)
        return defaultdict(int, mapping) if kind is defaultdict else kind(mapping)

    lhs, rhs = _strict_key(make(reverse=False)), _strict_key(make(reverse=True))
    assert lhs == rhs
    assert _pickle_key(lhs) == _pickle_key(rhs)


@pytest.mark.parametrize("keys", [(frozenset({1}), frozenset({2})), (1, float("nan"))])
def test_to_hashable_partial_orders(keys: tuple) -> None:
    a, b = keys
    assert _strict_key({a: 1, b: 2}) == _strict_key({b: 2, a: 1})


def test_to_hashable_opaque_keys() -> None:
    class Opaque:
        def __init__(self, value: int) -> None:
            self.value = value

    class ConstantRepr(Opaque):
        def __repr__(self) -> str:
            return "constant repr"

    class Unpicklable(Opaque):
        def __reduce__(self) -> Any:
            raise TypeError

        def __repr__(self) -> str:
            return str(self.value)

    class NoRepr(Unpicklable):
        def __repr__(self) -> str:
            raise ValueError

    for cls in (Opaque, ConstantRepr, Unpicklable):
        a, b = cls(1), cls(2)
        assert to_hashable({"test": 0, b: 2, a: 1}) == to_hashable({a: 1, b: 2, "test": 0})
    no_repr = NoRepr(1)
    assert to_hashable({no_repr: 1, "test": 0}) == to_hashable({"test": 0, no_repr: 1})


def test_to_hashable_stable_across_hash_seeds() -> None:
    script = """
from decimal import Decimal
from pipefunc.cache import _pickle_key, to_hashable
keys = {'xy', 'ab', b'z', (0, 'c'), ('d', 0), None, 1j, frozenset({2}), Decimal('NaN')}
print(_pickle_key(to_hashable(({key: 0 for key in keys}, keys))))
"""
    results = [
        subprocess.check_output(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": seed},
            timeout=15,
        )
        for seed in ("1", "2")
    ]
    assert results[0] == results[1]


@pytest.mark.parametrize("dtype", [np.int64, object])
def test_to_hashable_numpy_matrix(dtype: Any) -> None:
    with pytest.warns(PendingDeprecationWarning):
        matrix = np.matrix([[1, 2], [3, 4]], dtype=dtype)
    assert _strict_key(matrix) == (M, np.matrix, ((2, 2), matrix.dtype.str, (1, 2, 3, 4)))


def test_to_hashable_numpy_structured_and_void() -> None:
    dtype = np.dtype(
        [("x", "i4", (2,)), ("nested", [("date", "M8[D]"), ("delta", "m8[ns]")])],
        align=True,
    )
    arr = np.zeros(2, dtype=dtype)
    arr["nested"]["date"][0] = np.datetime64("NaT", "D")
    arr["nested"]["delta"][0] = np.timedelta64("NaT", "ns")
    assert _strict_key(arr) == _strict_key(arr.copy())
    assert _strict_key(arr) != _strict_key(arr[::-1])
    assert _strict_key(arr) != _strict_key(arr.view(np.recarray))
    plain = np.zeros(1, dtype=[("x", "i4")])
    renamed = plain.view([("y", "i4")])
    raw = plain.view("V4")
    assert len({_strict_key(array) for array in (plain, renamed, raw)}) == 3
    assert len({_strict_key(array[0]) for array in (plain, renamed, raw)}) == 3
    readonly = plain.copy()
    readonly.setflags(write=False)
    assert _strict_key(readonly[0]) == _strict_key(plain[0])
    union = np.dtype({"names": ["x", "y"], "formats": [("i2", 2), "i4"], "offsets": [0, 0]})
    other = np.dtype({"names": ["x", "y"], "formats": [("i2", 2), "u4"], "offsets": [0, 0]})
    assert _strict_key(np.zeros(1, dtype=union)) != _strict_key(np.zeros(1, dtype=other))


@pytest.mark.parametrize("dtype", ["i4", object, [("x", "i4"), ("y", "f8")]])
def test_to_hashable_numpy_masked_array(dtype: Any) -> None:
    data = np.ones(2, dtype=dtype)
    if dtype is object:
        data[0] = {"x": [1]}
    array = np.ma.array(data)
    explicit = np.ma.array(data, mask=[False, False])
    masked = np.ma.array(data, mask=[False, True])
    assert _strict_key(array) == _strict_key(explicit)
    assert _strict_key(array) != _strict_key(masked)
    assert _strict_key(array) != _strict_key(data)
    explicit.fill_value = 2
    assert _strict_key(array) != _strict_key(explicit)


def test_to_hashable_numpy_masked_constant() -> None:
    assert _strict_key(np.ma.masked) == _strict_key(np.ma.masked)


def test_to_hashable_nested_structures() -> None:
    nested = {"a": [1, 2, {"b": (3, 4)}], "c": {5, 6}}
    result = to_hashable(nested)
    expected = (
        M,
        dict,
        (("a", (M, list, (1, 2, (M, dict, (("b", (3, 4)),))))), ("c", (M, set, (5, 6)))),
    )
    assert result == expected


def test_to_hashable_unhashable_object() -> None:
    class Unhashable:
        def __hash__(self):
            msg = "unhashable type"
            raise TypeError(msg)

    obj = Unhashable()
    result = to_hashable(obj, fallback_to_pickle=True)
    assert result == (M, Unhashable, _cloudpickle_key(obj))


def test_to_hashable_unhashable_object_no_fallback() -> None:
    class Unhashable:
        def __hash__(self):
            msg = "unhashable type"
            raise TypeError(msg)

    obj = Unhashable()
    with pytest.raises(TypeError):
        to_hashable(obj, fallback_to_pickle=False)


def test_to_hashable_custom_hashable_object() -> None:
    class CustomHashable:
        def __hash__(self):
            return 42

    obj = CustomHashable()
    result = to_hashable(obj)
    assert result == obj


@pytest.mark.parametrize(
    ("obj", "expected"),
    [
        (None, None),
        (True, True),
        (False, False),
        (42, 42),
        (3.14, 3.14),
        ("hello", "hello"),
        (complex(1, 2), complex(1, 2)),
        (b"bytes", b"bytes"),
        (bytearray(b"bytearray"), (M, bytearray, tuple(bytearray(b"bytearray")))),
    ],
)
def test_to_hashable_builtin_types(obj: Any, expected: Any) -> None:
    assert to_hashable(obj) == expected


def test_to_hashable_recursive_structure() -> None:
    lst: list[Any] = [1, 2]
    lst.append(lst)
    with pytest.raises(RecursionError):
        to_hashable(lst)


def test_hash_duplicates():
    x1 = (list, (1,))
    h1 = to_hashable(x1)
    x2 = [1]
    h2 = to_hashable(x2)
    assert h1 != h2
    assert hash(h1) != hash(h2)


def test_unhashable_type():
    # Test the case where a hash(type(obj)) AND hash(obj) doesn't work
    class Meta(type):
        def __hash__(cls):
            msg = "Not implemented"
            raise NotImplementedError(msg)

    class Unhashable(metaclass=Meta):
        def __hash__(self):
            msg = "Not implemented"
            raise NotImplementedError(msg)

    with pytest.raises(NotImplementedError, match="Not implemented"):
        hash(Unhashable)
    with pytest.raises(NotImplementedError, match="Not implemented"):
        hash(Unhashable())

    x = Unhashable()
    with pytest.raises(
        UnhashableError,
        match="cannot be hashed using `pipefunc.cache.to_hashable`",
    ):
        to_hashable(x, fallback_to_pickle=True)

    class UnhashableWithMeta(metaclass=Meta):  # only hash(type(obj)) works
        def __hash__(self) -> int:
            return 1

    x = UnhashableWithMeta()
    assert to_hashable(x) == x
