import array
import hashlib
import importlib.util
import os
import pickle
import subprocess
import sys
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from itertools import count
from types import ModuleType
from typing import Any, NamedTuple
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from pipefunc.cache import (
    _HASH_MARKER,
    LRUCache,
    SimpleCache,
    UnhashableError,
    _cloudpickle_key,
    _pickle_key,
    _TaggedKey,
    memoize,
    to_hashable,
)

M = _HASH_MARKER


@pytest.fixture
def pd() -> ModuleType:
    if importlib.util.find_spec("pandas") is None:
        pytest.skip("pandas not installed")
    import pandas as pd

    return pd


@pytest.fixture
def pl() -> ModuleType:
    if importlib.util.find_spec("polars") is None:
        pytest.skip("polars not installed")
    import polars as pl

    return pl


class _Pair(NamedTuple):
    first: Any
    second: Any


class _TwoArgumentTuple(tuple):
    __slots__ = ()

    def __new__(cls, a: Any, b: Any) -> "_TwoArgumentTuple":
        return super().__new__(cls, (a, b))


class _ComplexSubclass(complex):
    pass


class _FloatSubclass(float):
    pass


def _counted_lookup(cache: SimpleCache | LRUCache) -> Callable[..., int]:
    calls = count(1)
    return memoize(cache=cache)(lambda *_: next(calls))


def _dtype_key(dtype: Any) -> tuple[str, str]:
    if isinstance(dtype, np.dtype):
        return "np.dtype", dtype.str
    return type(dtype).__qualname__, repr(dtype)


def _indexed_series(pd: ModuleType, index: Any) -> Any:
    return pd.Series(range(len(index)), index=index)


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
        (frozenset([1, 2, 3]), (M, frozenset, (1, 2, 3))),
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


def test_to_hashable_numpy_object_array_with_unhashable_elements() -> None:
    arr = np.empty(2, dtype=object)
    arr[0] = [1, 2]
    arr[1] = np.array([3, 4])
    result = to_hashable(arr)
    hash(result)
    assert result[2][0] == (2,)  # type: ignore[index]
    assert result[2][1] == "|O"  # type: ignore[index]
    assert result[2][2] == (to_hashable([1, 2]), to_hashable(np.array([3, 4])))  # type: ignore[index]

    other = np.empty(2, dtype=object)
    other[0] = [1, 2]
    other[1] = np.array([3, 5])
    assert to_hashable(other) != result

    class Unhashable:
        __hash__ = None  # type: ignore[assignment]

    unhashable = np.empty(1, dtype=object)
    unhashable[0] = Unhashable()
    with pytest.raises(UnhashableError):
        to_hashable(unhashable, fallback_to_pickle=False)


def test_to_hashable_pandas_series(pd: ModuleType) -> None:
    series = pd.Series([1, 2, 3], name="test")
    payload = (
        "test",
        _dtype_key(series.dtype),
        ("RangeIndex", None, 0, 3, 1),
        (1, 2, 3),
    )
    assert to_hashable(series) == (M, pd.Series, payload)


def test_to_hashable_pandas_dataframe(pd: ModuleType) -> None:
    df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
    payload = (
        ("RangeIndex", None, 0, 2, 1),
        ("Index", None, _dtype_key(df.columns.dtype), None, ("A", "B")),
        ((_dtype_key(df["A"].dtype), (1, 2)), (_dtype_key(df["B"].dtype), (3, 4))),
    )
    assert to_hashable(df) == (M, pd.DataFrame, payload)


def test_to_hashable_polars_dataframe(pl: ModuleType) -> None:
    df = pl.DataFrame({"A": [1, 2], "B": [3, 4]})
    payload = (("A", "Int64", (M, list, (1, 2))), ("B", "Int64", (M, list, (3, 4))))
    assert to_hashable(df) == (M, pl.DataFrame, payload)


@pytest.mark.parametrize(
    ("dtype", "values"),
    [("Int64", (1, 2, 3)), ("Int32", (1, 2, 3)), ("Int64", (1, None, 3))],
)
def test_to_hashable_polars_series(pl: ModuleType, dtype: str, values: tuple) -> None:
    series = pl.Series("test", values, dtype=getattr(pl, dtype))
    assert to_hashable(series) == (M, pl.Series, ("test", dtype, (M, list, values)))


@pytest.mark.parametrize("kind", ["series", "dataframe"])
def test_to_hashable_pandas_index_labels(pd: ModuleType, kind: str) -> None:
    def make(index: Any) -> Any:
        if kind == "series":
            return _indexed_series(pd, index)
        return pd.DataFrame({"x": [1, 2]}, index=index)

    obj = make(pd.Index([1, 1], name="a"))
    key = _strict_key(obj)
    assert key == _strict_key(obj.copy())
    assert key != _strict_key(make(pd.Index([1, 2], name="a")))
    assert key != _strict_key(make(pd.Index([1, 1], name="b")))


def test_standalone_pandas_indexes_use_pickle_fallback(pd: ModuleType) -> None:
    multiindex = pd.MultiIndex.from_tuples([("x", None)])
    for index in (
        pd.Index([1, 2]),
        pd.RangeIndex(2),
        pd.date_range("2025-01-01", periods=2, tz="UTC"),
        multiindex,
        multiindex.to_flat_index(),
        pd.Index(
            [
                np.float64(1),
                pd.Timestamp("2025-01-01", tz="America/New_York"),
                pd.Timestamp("2025-01-01", tz="UTC"),
            ],
            dtype=object,
        ),
    ):
        assert to_hashable(index) == (M, type(index), _cloudpickle_key(index))
        with pytest.raises(UnhashableError):
            to_hashable(index, fallback_to_pickle=False)


def test_to_hashable_pandas_multiindex(pd: ModuleType) -> None:
    def key_for(index: Any) -> Any:
        return _strict_key(_indexed_series(pd, index))

    idx = pd.MultiIndex.from_tuples([("x", 1), ("y", 2)], names=[1, 0])
    key = key_for(idx)
    assert key == key_for(idx.copy())
    assert key != key_for(idx.set_names([0, 1]))
    assert key != key_for(idx[::-1])
    sorted_idx = pd.MultiIndex.from_tuples(idx.to_list(), names=idx.names, sortorder=0)
    assert key != key_for(sorted_idx)
    sortorder = memoize(cache=SimpleCache())(lambda series: series.index.sortorder)
    assert sortorder(_indexed_series(pd, idx)) is None
    assert sortorder(_indexed_series(pd, sorted_idx)) == 0
    subset = idx[:1]
    assert key_for(subset) != key_for(subset.remove_unused_levels())
    empty_int = pd.MultiIndex.from_arrays([np.array([], dtype="int64"), []], names=[1, 0])
    empty_float = pd.MultiIndex.from_arrays([np.array([], dtype="float64"), []], names=[1, 0])
    assert key_for(empty_int) != key_for(empty_float)


def test_to_hashable_with_pandas_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pandas", None)
    assert to_hashable(1) == 1
    assert to_hashable([1]) == (M, list, (1,))


def test_to_hashable_pandas_range_index(pd: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(self):
        pytest.fail("A RangeIndex key must not materialize its labels")

    monkeypatch.setattr(pd.RangeIndex, "to_list", fail)
    index = pd.RangeIndex(2, 10**9, 3, name="row")
    assert _strict_key(pd.DataFrame(index=index))[2][0] == ("RangeIndex", "row", 2, 10**9, 3)
    assert _strict_key(_indexed_series(pd, pd.RangeIndex(3))) != _strict_key(
        _indexed_series(pd, pd.Index([0, 1, 2])),
    )


def test_to_hashable_pandas_index_frequency(pd: ModuleType) -> None:
    index = pd.date_range("2025-01-01", periods=3, freq="D")
    no_freq = pd.DatetimeIndex(index.to_numpy())
    assert _strict_key(pd.Series([1, 2, 3], index=index)) != _strict_key(
        pd.Series([1, 2, 3], index=no_freq),
    )


@pytest.mark.parametrize("calendar_type", ["holidays", "weekmask"])
def test_to_hashable_pandas_business_day_calendars(pd: ModuleType, calendar_type: str) -> None:
    if calendar_type == "holidays":
        offsets = [
            pd.offsets.CustomBusinessDay(holidays=[day]) for day in ("2025-01-06", "2025-01-07")
        ]
    else:
        offsets = [
            pd.offsets.CustomBusinessDay(calendar=np.busdaycalendar(weekmask=week))
            for week in ("Tue Thu Fri", "Mon Wed Fri")
        ]
    first, second = [pd.date_range("2025-01-03", periods=1, freq=freq) for freq in offsets]
    assert first.to_list() == second.to_list()
    assert first.freqstr == second.freqstr == "C"
    first_series, second_series = _indexed_series(pd, first), _indexed_series(pd, second)
    first_key, second_key = _strict_key(first_series), _strict_key(second_series)
    assert first_key != second_key
    assert _pickle_key(first_key) != _pickle_key(second_key)

    shift = memoize(cache=SimpleCache())(lambda series: series.index.shift(1)[0])
    assert shift(first_series) == pd.Timestamp("2025-01-07")
    assert shift(second_series) == pd.Timestamp("2025-01-06")


@pytest.mark.parametrize("scalar", [complex, np.complex64, _ComplexSubclass])
def test_complex_missing_values_hit_cache_and_keep_finite_parts(
    pd: ModuleType,
    scalar: type,
) -> None:
    # Pandas 3.1's dtype inference can replace both components with NaN.
    dtype = "complex128" if scalar is complex else object

    def make(real: float) -> Any:
        return _indexed_series(pd, pd.Index([scalar(complex(real, float("nan")))], dtype=dtype))

    lookup = _counted_lookup(SimpleCache())
    mixed = [1 + 2j, complex("nan")]
    assert (
        lookup(_indexed_series(pd, pd.Index(mixed)))
        == lookup(_indexed_series(pd, pd.Index(mixed)))
        == 1
    )
    assert lookup(make(1.0)) == lookup(make(1.0)) == 2
    assert lookup(make(2.0)) == lookup(make(2.0)) == 3
    assert _strict_key(make(1.0)) != _strict_key(make(2.0))
    missing = [complex(1.0, float("nan"))]
    assert lookup(_indexed_series(pd, pd.Index(missing))) == lookup(
        _indexed_series(pd, pd.Index(missing)),
    )


def test_to_hashable_pandas_na_in_hashable_tuples(pd: ModuleType) -> None:
    pair = _Pair(1, (2, 3))
    assert to_hashable(pair) is pair
    assert to_hashable((pd.NA,)) != to_hashable((1,))
    normalized = to_hashable(_Pair(1, (pd.NA,)))
    assert type(normalized) is _Pair
    assert normalized == _Pair(1, (to_hashable(pd.NA),))

    class Tag(tuple):
        __slots__ = ()

        def __hash__(self) -> int:
            return 42

    tag = to_hashable(Tag((pd.NA, [1])))
    assert tag == (M, Tag, (to_hashable(pd.NA), (M, list, (1,))))
    assert tag != to_hashable((pd.NA, [1]))
    assert _strict_key(pd.Series([(pd.NA,)], dtype=object)) != _strict_key(
        pd.Series([(1,)], dtype=object),
    )

    lookup = _counted_lookup(LRUCache(shared=False))
    assert lookup(pd.NA, 1) == lookup(pd.NA, 1) == 1
    assert lookup(2, 1) == lookup(2, 1) == 2


def test_to_hashable_pandas_na_in_custom_tuple_constructor(pd: ModuleType) -> None:
    key = _strict_key(_TwoArgumentTuple(1, pd.NA))
    assert key == _strict_key(_TwoArgumentTuple(1, pd.NA))
    assert key != _strict_key((1, pd.NA))


def test_to_hashable_pandas_nullable_values(pd: ModuleType) -> None:
    assert _strict_key(pd.NA) != _strict_key((M, "pandas.NA"))
    assert _strict_key([1, pd.NA]) != _strict_key([1, 2])
    series = pd.Series([1, pd.NA], dtype="Int64", name=pd.NA)
    assert _strict_key(series) == _strict_key(series.copy())
    assert _strict_key(series) != _strict_key(series.fillna(2))
    missing_index = pd.Index([pd.NA], dtype="Int64")
    assert _strict_key(_indexed_series(pd, missing_index)) != _strict_key(
        _indexed_series(pd, pd.Index([2], dtype="Int64")),
    )
    mapping = {1: "one", pd.NA: "missing"}
    assert _strict_key(mapping) == _strict_key(dict(reversed(list(mapping.items()))))
    assert _strict_key(mapping) != _strict_key({1: "one", "missing": "missing"})


def test_to_hashable_pandas_categorical_dtype(pd: ModuleType) -> None:
    categories = list(range(50))
    series = pd.Series(pd.Categorical([0], categories=categories))
    for other in (
        series.cat.rename_categories([*categories[:25], 100, *categories[26:]]),
        series.cat.reorder_categories(categories[::-1]),
        series.cat.as_ordered(),
    ):
        assert _strict_key(series) != _strict_key(other)


@pytest.mark.parametrize("selection", ["missing", "strided", "empty"])
def test_pandas_categorical_arrays_use_codes(pd: ModuleType, selection: str) -> None:
    categories = pd.Index([np.float64(1), (0, 2)], dtype=object)
    series = pd.Series(pd.Categorical.from_codes([0, -1, 1, 0], categories=categories))
    if selection == "strided":
        series = series.iloc[::2]
    elif selection == "empty":
        series = series.iloc[:0]

    codes = series.array.codes.tobytes()
    key = _strict_key(series)
    assert key[2][-1] == codes
    assert _strict_key(series.to_frame("v"))[2][2] == ((key[2][1], codes),)
    index_key = _strict_key(_indexed_series(pd, pd.CategoricalIndex(series.array)))[2][2]
    assert index_key[-1] == codes
    assert index_key[2][1][-1][0] == _TaggedKey("numpy.scalar", (np.float64, np.float64(1)))


def test_lru_handles_categorical_numpy_scalar_and_tuple(pd: ModuleType) -> None:
    categories = pd.Index([np.float64(1), (0, 2)], dtype=object)
    first, second = (
        pd.Series(pd.Categorical.from_codes([i], categories=categories)) for i in (0, 1)
    )
    lookup = _counted_lookup(LRUCache(shared=False))
    assert lookup(first) == 1
    assert lookup(second) == lookup(second) == 2


def test_pandas_index_preserves_numpy_dtype_metadata(pd: ModuleType) -> None:
    variants = [
        _indexed_series(pd, pd.Index([12.0], dtype=np.dtype("f8", metadata={"unit": u})))
        for u in ("m", "s")
    ]
    first, second = map(_strict_key, variants)
    assert first != second
    assert _pickle_key(first) != _pickle_key(second)
    unit = memoize(cache=SimpleCache())(lambda series: series.index.dtype.metadata["unit"])
    assert [unit(series) for series in variants] == ["m", "s"]


@pytest.mark.parametrize("cache_type", ["simple", "lru"])
@pytest.mark.parametrize("as_datetime", [False, True])
def test_mixed_timezone_index_cache_keys(
    pd: ModuleType,
    cache_type: str,
    as_datetime: bool,
) -> None:
    cache = SimpleCache() if cache_type == "simple" else LRUCache(shared=False)
    hour = memoize(cache=cache)(lambda series: pd.Timestamp(series.index[0]).hour)
    utc = pd.Timestamp("2025-01-01 09:00", tz="UTC")
    new_york = utc.tz_convert("America/New_York")
    berlin = utc.tz_convert("Europe/Berlin")
    if as_datetime:
        utc, new_york, berlin = [value.to_pydatetime() for value in (utc, new_york, berlin)]

    def make(value: Any) -> Any:
        return _indexed_series(pd, pd.Index([value, berlin], dtype=object))

    first, second = make(utc), make(new_york)
    if cache_type == "lru":
        assert hour(make(np.datetime64("2025-01-01"))) == 0
    assert hour(first) == 9
    assert hour(second) == hour(second) == 4


@pytest.mark.parametrize("as_frame", [False, True])
def test_mixed_timezone_values_preserve_dst_fold(pd: ModuleType, as_frame: bool) -> None:
    ny = ZoneInfo("America/New_York")
    utc = datetime(2025, 11, 2, tzinfo=timezone.utc)

    def make(fold: int) -> Any:
        local = datetime(2025, 11, 2, 1, 30, tzinfo=ny, fold=fold)
        values = pd.Series([local, utc], dtype=object)
        return values.to_frame("x") if as_frame else values

    timestamp = memoize(cache=SimpleCache())(
        lambda values: (values.iloc[0, 0] if as_frame else values.iloc[0]).timestamp(),
    )
    assert timestamp(make(0)) == 1762061400
    assert timestamp(make(1)) == timestamp(make(1)) == 1762065000


@pytest.mark.parametrize("as_frame", [False, True])
def test_lru_handles_mixed_numpy_scalars_and_sequences(pd: ModuleType, as_frame: bool) -> None:
    if as_frame:
        first = pd.DataFrame({"x": [np.float64(1.0), "a"]})
        second = pd.DataFrame({"x": [(1.0, 2.0), "a"]})
    else:
        first = pd.Series([np.int64(1), "a"])
        second = pd.Series([[1], "a"])
    lookup = _counted_lookup(LRUCache(shared=False))
    assert lookup(first) == 1
    assert lookup(second) == lookup(second.copy()) == 2


@pytest.mark.parametrize("missing", ["flat-index-label", "axis-name"])
def test_shared_lru_evicts_missing_index_metadata(pd: ModuleType, missing: str) -> None:
    if missing == "flat-index-label":
        index = pd.MultiIndex.from_tuples([("x", None)]).to_flat_index()
        first = pd.DataFrame({"v": [1]}, index=index)
    else:
        first = pd.DataFrame({"v": [1]}).rename_axis(float("nan"))
    second = first.assign(v=[2])
    cache = LRUCache(shared=True, max_size=1)
    lookup = _counted_lookup(cache)
    assert lookup(first) == lookup(first.copy()) == 1
    assert lookup(second) == lookup(second.copy()) == 2
    assert len(cache) == 1
    assert lookup(first) == 3


@pytest.mark.parametrize("selection", ["full", "strided", "empty", "nat"])
def test_pandas_aware_datetime_arrays_use_asi8(pd: ModuleType, selection: str) -> None:
    series = pd.Series(pd.date_range("2026-01-01", periods=5, tz=ZoneInfo("Europe/Berlin")))
    if selection == "strided":
        series = series.iloc[::2]
        assert not series.array.asi8.flags.c_contiguous
    elif selection == "empty":
        series = series.iloc[:0]
    elif selection == "nat":
        series.iloc[1] = pd.NaT

    data = series.array.asi8.tobytes()
    key = _strict_key(series)
    assert key[2][-1] == data
    assert _strict_key(series.to_frame("v"))[2][2] == ((key[2][1], data),)
    lookup = _counted_lookup(SimpleCache())
    assert lookup(series) == lookup(series.copy()) == 1


def test_pandas_aware_datetime_index_levels_use_asi8(pd: ModuleType) -> None:
    index = pd.date_range("2026-01-01", periods=3, tz=ZoneInfo("Europe/Berlin"))
    series = _indexed_series(pd, index)
    data = index.array.asi8.tobytes()
    assert _strict_key(series)[2][2][-1] == data
    assert _strict_key(series.to_frame("v"))[2][0][-1] == data
    multi = pd.MultiIndex.from_arrays([index, [1, 2, 3]])
    assert _strict_key(_indexed_series(pd, multi))[2][2][2][0][-1] == data


def test_pandas_aware_datetime_arrays_keep_dst_fold(pd: ModuleType) -> None:
    ny = ZoneInfo("America/New_York")
    first, second = (
        pd.Series([datetime(2025, 11, 2, 1, 30, tzinfo=ny, fold=fold)]) for fold in (0, 1)
    )
    assert _strict_key(first) != _strict_key(second)
    timestamp = memoize(cache=SimpleCache())(lambda series: series.iloc[0].timestamp())
    assert timestamp(first) == 1762061400
    assert timestamp(second) == timestamp(second.copy()) == 1762065000


def test_to_hashable_pandas_column_metadata(pd: ModuleType) -> None:
    df = pd.DataFrame([[1, 2]], columns=["x", "x"])
    assert _strict_key(df) != _strict_key(df.iloc[:, ::-1])
    assert _strict_key(df) != _strict_key(df.iloc[:, 1:])
    distinct = df.set_axis(["x", "y"], axis=1)
    assert _strict_key(distinct) != _strict_key(distinct.iloc[:, ::-1])
    assert _strict_key(df) != _strict_key(df.rename_axis("columns", axis=1))
    dates = pd.Series(pd.date_range("2020-01-01", periods=1, tz="UTC"))
    assert _strict_key(dates) != _strict_key(dates.dt.tz_convert("Europe/Paris"))


@pytest.mark.parametrize("as_frame", [False, True])
def test_to_hashable_polars_schema(pl: ModuleType, as_frame: bool) -> None:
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


def test_to_hashable_polars_column_order(pl: ModuleType) -> None:
    df = pl.DataFrame({"a": [1], "b": [2]})
    assert _strict_key(df) != _strict_key(df.select("b", "a"))


@pytest.mark.parametrize("library", ["pandas", "polars", "numpy"])
def test_to_hashable_object_values_without_pickle(
    library: str,
    request: pytest.FixtureRequest,
) -> None:
    class Unsupported:
        __hash__ = None  # type: ignore[assignment]

    def containers(value: Any) -> tuple:
        if library == "pandas":
            pd = request.getfixturevalue("pd")
            series = pd.Series([value], dtype=object)
            return series, series.to_frame()
        if library == "polars":
            pl = request.getfixturevalue("pl")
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
frozen = frozenset({'a', 'b', 'c'})
keys = {'xy', 'ab', b'z', (0, 'c'), ('d', 0), None, 1j, frozen, Decimal('NaN')}
for obj in (frozen, (frozen,), {frozen: 0, 1: 1}, ({key: 0 for key in keys}, keys), [{1: frozenset({frozen, 'tag'})}]):
    print(_pickle_key(to_hashable(obj)))
"""
    results = [
        subprocess.check_output(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": seed},
            timeout=15,
        )
        for seed in ("1", "2", "4")
    ]
    assert len(set(results)) == 1


def test_pickle_key_matches_stdlib_pickle() -> None:
    shared = [1, "x"]
    for key in ((dict, {None: shared}, shared), frozenset({1, 2}), (1, 2)):
        payload = pickle.dumps(key, protocol=pickle.HIGHEST_PROTOCOL)
        assert _pickle_key(key) == hashlib.md5(payload).hexdigest()  # noqa: S324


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


def test_to_hashable_numpy_dtype_layout() -> None:
    fields = [("a", "i4"), ("b", "i4")]
    plain = np.dtype(fields)
    aligned = np.dtype(fields, align=True)
    overlap = np.dtype(
        {"names": ["a", "b"], "formats": ["i4", "i4"], "offsets": [0, 0], "itemsize": 8},
    )
    title = np.dtype([(("title", "a"), "i4"), ("b", "i4")])
    nested = np.dtype([("a", [("b", "i4")]), ("b", "i4")])
    subarray = np.dtype([("a", "i4", (1,)), ("b", "i4")])
    dtypes = (plain, aligned, overlap, title, nested, subarray)
    assert len({_strict_key(np.zeros(0, dtype=d)) for d in dtypes}) == len(dtypes)


@pytest.mark.parametrize("kind", ["plain", "field", "subarray"])
def test_to_hashable_numpy_dtype_metadata(kind: str) -> None:
    def make(unit: str) -> np.ndarray:
        dtype: np.dtype[Any] = np.dtype("i4", metadata={"unit": [unit]})
        if kind == "field":
            dtype = np.dtype([("x", dtype)])
        elif kind == "subarray":
            dtype = np.dtype([("x", dtype, (2,))])
        return np.zeros(1, dtype=dtype)

    assert _strict_key(make("m")) == _strict_key(make("m"))
    assert _strict_key(make("m")) != _strict_key(make("s"))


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
    before = _strict_key(masked)
    masked.harden_mask()
    assert before != _strict_key(masked)


@pytest.mark.parametrize("cache_type", ["simple", "lru"])
@pytest.mark.parametrize(
    "kind",
    [
        "pandas-index",
        "pandas-series",
        "pandas-dates",
        "pandas-object",
        "datetime-mask",
        "timedelta-mask",
        "float-mask",
        "masked",
        "structured",
        "structured-list",
        "structured-subarray",
    ],
)
def test_missing_values_hit_cache_on_repeat(
    cache_type: str,
    kind: str,
    request: pytest.FixtureRequest,
) -> None:
    def make() -> Any:
        nan, nat = float("nan"), np.datetime64("NaT", "D")
        if kind.startswith("pandas-"):
            pd = request.getfixturevalue("pd")
            return {
                "pandas-index": lambda: _indexed_series(pd, pd.Index([1.0, nan])),
                "pandas-series": lambda: pd.Series([1.0, nan]),
                "pandas-dates": lambda: pd.Series([pd.Timestamp("2025-01-01"), pd.NaT]),
                "pandas-object": lambda: pd.Series(
                    [_FloatSubclass("nan"), np.float64(nan), nat, np.timedelta64("NaT", "s")],
                    dtype=object,
                ),
            }[kind]()
        return {
            "datetime-mask": lambda: np.ma.array(["2025-01-01"], dtype="datetime64[D]"),
            "timedelta-mask": lambda: np.ma.array([1], dtype="timedelta64[s]"),
            "float-mask": lambda: np.ma.array([1], dtype="float32", fill_value=np.float32(nan)),
            "masked": lambda: np.ma.masked_invalid([1.0, nan]),
            "structured": lambda: np.array(
                [(nan, (nat,))],
                dtype=[("x", "f8"), ("nested", [("date", "M8[D]")])],
            ),
            "structured-list": lambda: np.array([([nan, (nat,)],)], dtype=[("x", "O")]),
            "structured-subarray": lambda: np.array([([1.0, nan],)], dtype=[("x", "f8", (2,))]),
        }[kind]()

    lookup = _counted_lookup(SimpleCache() if cache_type == "simple" else LRUCache(shared=False))
    obj = make()
    assert lookup(obj) == lookup(obj) == lookup(make()) == 1


@pytest.mark.parametrize(
    ("missing", "finite", "dtype"),
    [(float("nan"), 1.0, "float64"), ("NaT", "2025-01-01", "datetime64[D]")],
)
def test_lru_cache_hits_with_missing_and_finite_numpy_values(
    missing: Any,
    finite: Any,
    dtype: str,
) -> None:
    cache = LRUCache(shared=False)
    lookup = memoize(cache=cache)(len)
    assert lookup(np.ma.array([missing], dtype=dtype)) == 1
    assert lookup(np.ma.array([finite], dtype=dtype)) == 1
    assert lookup(np.ma.array([finite], dtype=dtype)) == 1
    assert len(cache) == 2


def test_memoize_distinguishes_readonly_numpy_void_dtypes() -> None:
    @memoize(cache=SimpleCache())
    def name(value: np.void) -> str:
        assert value.dtype.names is not None
        return value.dtype.names[0]

    first = np.zeros(1, dtype=[("x", "i4")])
    second = np.zeros(1, dtype=[("y", "i4")])
    for arr in (first, second):
        arr.setflags(write=False)
    assert name(first[0]) == "x"
    assert name(second[0]) == "y"


def test_to_hashable_numpy_masked_constant() -> None:
    assert _strict_key(np.ma.masked) == _strict_key(np.ma.masked)


@dataclass(frozen=True)
class _CentralTime(tzinfo):
    region: str

    def utcoffset(self, _dt: datetime | None, /) -> timedelta:
        return timedelta(hours=-6)

    def tzname(self, _dt: datetime | None, /) -> str:
        return "CST"

    def dst(self, _dt: datetime | None, /) -> timedelta:
        return timedelta(0)


def test_numpy_aware_datetime_keys_distinguish_zones_with_same_abbreviation() -> None:
    first, second = (
        _strict_key(np.ma.array([datetime(2025, 1, 1, tzinfo=_CentralTime(region))], dtype=object))
        for region in ("America/Chicago", "America/Mexico_City")
    )
    assert first != second
    assert _pickle_key(first) != _pickle_key(second)


def test_dateutil_timezone_keys_without_pickle_fallback(pd: ModuleType) -> None:
    tz = pytest.importorskip("dateutil.tz")

    for series in (
        pd.Series(pd.date_range("2026-01-01", periods=2, tz=tz.UTC)),
        pd.Series(pd.date_range("2026-01-01", periods=2, tz=tz.tzoffset(None, 19800))),
        pd.Series([datetime(2026, 1, 1, tzinfo=tz.tzoffset(None, 19800))], dtype=object),
    ):
        _strict_key(series)

    first, second = (
        _strict_key(pd.Series([datetime(2026, 1, 1, tzinfo=tz.gettz(name))], dtype=object))
        for name in ("America/Chicago", "America/Mexico_City")
    )
    assert first != second
    assert _pickle_key(first) != _pickle_key(second)


def test_datetime_keys_distinguish_timezone_providers_with_the_same_name() -> None:
    # Pickle cannot serialize this local type, just as with pytz's dynamic classes.
    class LocalChicago(_CentralTime):
        zone = "America/Chicago"

    first, second = (
        _strict_key(np.ma.array([datetime(2026, 1, 1, tzinfo=zone)], dtype=object))
        for zone in (ZoneInfo(LocalChicago.zone), LocalChicago(LocalChicago.zone))
    )
    assert first != second
    assert _pickle_key(first) != _pickle_key(second)


def test_numpy_aware_datetime_keys_independent_of_pandas(
    pd: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instant = datetime(2025, 1, 1, tzinfo=timezone.utc)
    arrays: tuple[np.ndarray, np.ndarray] = (
        np.ma.array([instant], dtype=object),
        np.array([(instant,)], dtype=[("x", object)]),
    )
    keys = tuple(map(_strict_key, arrays))
    monkeypatch.setitem(sys.modules, "pandas", None)
    other = tuple(map(_strict_key, arrays))
    assert keys == other
    assert _pickle_key(keys) == _pickle_key(other)


def test_to_hashable_numpy_masked_pandas_nat_fill(pd: ModuleType) -> None:
    key = _strict_key(np.ma.array([1], dtype=object, fill_value=pd.NaT))
    assert key[2][-1] == _TaggedKey("pandas.NaT")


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
