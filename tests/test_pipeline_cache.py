"""Tests for `pipefunc.Pipeline` using cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from pipefunc import PipeFunc, Pipeline, pipefunc
from pipefunc.cache import _HASH_MARKER, LRUCache

if TYPE_CHECKING:
    from pathlib import Path


def test_tuple_outputs_with_cache() -> None:
    @pipefunc(
        output_name=("c", "_throw"),
        debug=True,
        cache=True,
        output_picker=dict.__getitem__,
    )
    def f_c(a, b):
        return {"c": a + b, "_throw": 1}

    @pipefunc(output_name=("d", "e"), cache=True)
    def f_d(b, c, x=1):
        return b * c, 1

    @pipefunc(output_name=("g", "h"), output_picker=getattr, cache=True)
    def f_g(c, e, x=1):
        from types import SimpleNamespace

        print(f"Called f_g with c={c} and e={e}")
        return SimpleNamespace(g=c + e, h=c - e)

    @pipefunc(output_name="i", cache=True)
    def f_i(h, g):
        return h + g

    pipeline = Pipeline(
        [f_c, f_d, f_g, f_i],
        cache_type="lru",
        cache_kwargs={"shared": False},
    )
    f = pipeline.func("i")
    r = f.call_full_output(a=1, b=2, x=3)["i"]
    assert r == f(a=1, b=2, x=3)
    key = (pipeline["d"]._cache_id, (("a", 1), ("b", 2), ("x", 3)))
    assert pipeline.cache is not None
    assert pipeline.cache.cache[key] == (6, 1)


def test_full_output_disk_cash(tmp_path: Path) -> None:
    from pipefunc import Pipeline

    @pipefunc(output_name="f1", cache=True)
    def f1(a, b):
        return a + b

    @pipefunc(output_name=("f2i", "f2j"), cache=True)
    def f2(f1):
        return 2 * f1, 1

    @pipefunc(output_name="f3", cache=True)
    def f3(a, f2i):
        return a + f2i

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(exist_ok=True)
    pipeline = Pipeline([f1, f2, f3], cache_type="disk", cache_kwargs={"cache_dir": cache_dir})
    pipeline("f3", a=1, b=2)
    func = pipeline.func("f3")
    assert func.call_full_output(a=1, b=2) == {
        "a": 1,
        "b": 2,
        "f1": 3,
        "f2i": 6,
        "f2j": 1,
        "f3": 7,
    }
    assert len(list(cache_dir.glob("*.pkl"))) == 3


def test_cache_regression() -> None:
    def f(a):
        return a

    pipeline = Pipeline([PipeFunc(f, output_name="c", cache=True)], cache_type="lru")
    ff = pipeline.func("c")
    assert ff(a=1) == 1
    assert ff(a=1) == 1  # should not raise an error


def test_full_output_cache() -> None:
    ran_f1 = False
    ran_f2 = False

    @pipefunc(output_name="c", cache=True)
    def f1(a, b):
        nonlocal ran_f1
        if ran_f2:
            raise RuntimeError
        ran_f1 = True
        return a + b

    @pipefunc(output_name="d", cache=True)
    def f2(b, c, x=1):
        nonlocal ran_f2
        if ran_f2:
            raise RuntimeError
        ran_f2 = True
        return b * c * x

    pipeline = Pipeline([f1, f2], cache_type="hybrid")
    f = pipeline.func("d")
    r = f.call_full_output(a=1, b=2, x=3)
    expected = {"a": 1, "b": 2, "c": 3, "d": 18, "x": 3}
    assert r == expected
    assert pipeline.cache is not None
    assert len(pipeline.cache) == 2
    r = f.call_full_output(a=1, b=2, x=3)
    assert r == expected
    r = f(a=1, b=2, x=3)
    assert r == 18


def test_simple_cache() -> None:
    @pipefunc(output_name="c", cache=True)
    def f(a, b):
        return a, b

    with pytest.raises(ValueError, match="Invalid cache type"):
        Pipeline([f], cache_type="not_exist")  # type: ignore[arg-type]
    pipeline = Pipeline([f], cache_type="simple")
    assert pipeline("c", a=1, b=2) == (1, 2)
    assert pipeline.cache is not None
    cid = pipeline["c"]._cache_id
    assert pipeline.cache.cache == {(cid, (("a", 1), ("b", 2))): (1, 2)}
    pipeline.cache.clear()
    assert pipeline("c", a={"a": 1}, b=[2]) == ({"a": 1}, [2])
    m = _HASH_MARKER
    assert pipeline.cache.cache == {
        (cid, (("a", (m, dict, (("a", 1),))), ("b", (m, list, (2,))))): ({"a": 1}, [2]),
    }
    assert len(pipeline.cache.cache) == 1
    pipeline.cache.clear()
    assert pipeline("c", a={"a"}, b=[2]) == ({"a"}, [2])
    assert pipeline.cache.cache == {
        (cid, (("a", (m, set, ("a",))), ("b", (m, list, (2,))))): ({"a"}, [2]),
    }
    assert len(pipeline.cache.cache) == 1


def test_cache_non_root_args() -> None:
    @pipefunc(output_name="c", cache=True)
    def f(a, b):
        return a + b

    @pipefunc(output_name="d", cache=True)
    def g(c, b):
        return c + b

    pipeline = Pipeline([f, g], cache_type="simple")
    # Won't populate cache because `c` is not a root argument
    assert pipeline("d", c=1, b=2) == 3
    assert pipeline.cache is not None
    assert pipeline.cache.cache == {}


def test_sharing_defaults() -> None:
    calls = {"f": 0, "g": 0}

    @pipefunc(output_name="c", defaults={"b": 1}, cache=True)
    def f(a, b):
        calls["f"] += 1
        return a + b

    @pipefunc(output_name="d", cache=True)
    def g(b, c):
        calls["g"] += 1
        return b + c

    pipeline = Pipeline([f, g], cache_type="simple")
    assert pipeline("d", a=1) == 3
    assert pipeline.cache is not None
    assert pipeline.cache.cache == {
        (pipeline["c"]._cache_id, (("a", 1), ("b", 1))): 2,
        (pipeline["d"]._cache_id, (("a", 1), ("b", 1))): 3,
    }
    # Call again, should use cache
    assert pipeline("d", a=1) == 3
    assert calls == {"f": 1, "g": 1}
    # reset calls because `map`'s keys are different anyway
    calls["f"] = 0
    calls["g"] = 0
    for _ in range(2):
        result = pipeline.map(inputs={"a": 1}, parallel=False, storage="dict")
        assert result["d"].output == 3
        assert calls == {"f": 1, "g": 1}
    for _ in range(2):
        # Call with different arguments
        result = pipeline.map(inputs={"a": 1, "b": 2}, parallel=False, storage="dict")
        assert result["d"].output == 5
        assert calls == {"f": 2, "g": 2}


@pytest.mark.parametrize(
    ("output_names", "auto_subpipeline"),
    [
        pytest.param(["metric"], False, id="output_names"),
        pytest.param(None, True, id="auto_subpipeline"),
    ],
)
def test_map_subpipeline_shares_cache(
    output_names: list[str] | None,
    auto_subpipeline: bool,
) -> None:
    calls = {"simulate": 0, "metric": 0}

    @pipefunc(output_name="sim", mapspec="x[i] -> sim[i]", cache=True)
    def simulate(x):
        calls["simulate"] += 1
        return x * 10

    @pipefunc(output_name="metric", mapspec="sim[i] -> metric[i]", cache=True)
    def metric(sim):
        calls["metric"] += 1
        return sim + 1

    pipeline = Pipeline(
        [simulate, metric],
        cache_type="hybrid",
        cache_kwargs={"shared": False},
    )
    for _ in range(2):
        pipeline.map(
            {"x": [1, 2, 3]},
            output_names=output_names,
            auto_subpipeline=auto_subpipeline,
            parallel=False,
            storage="dict",
        )

    assert calls == {"simulate": 3, "metric": 3}
    assert pipeline.cache is not None
    assert len(pipeline.cache) == 6


@pytest.mark.parametrize("library", ["pandas", "polars"])
def test_map_caches_distinct_dataframe_inputs(library: str) -> None:
    lib = pytest.importorskip(library)
    if library == "pandas":
        first = lib.DataFrame({"value": [1]}, index=[10])
        second = lib.DataFrame({"value": [1]}, index=[20])
        expected = ["10", "20"]
    else:
        first = lib.DataFrame({"value": [1]}, schema={"value": lib.Int32})
        second = lib.DataFrame({"value": [1]}, schema={"value": lib.Int64})
        expected = ["Int32", "Int64"]
    calls = 0

    @pipefunc(output_name="metadata", cache=True)
    def metadata(df: Any) -> str:
        nonlocal calls
        calls += 1
        return str(df.index[0] if library == "pandas" else df.dtypes[0])

    pipeline = Pipeline([metadata], cache_type="simple")
    for n, (df, value) in enumerate(zip((first, second), expected), start=1):
        for _ in range(2):
            result = pipeline.map({"df": df}, parallel=False, storage="dict")
            assert result["metadata"].output == value
            assert calls == n


def test_autoset_cache() -> None:
    @pipefunc(output_name="y", cache=True)
    def f(a):
        return a

    pipeline = Pipeline([f])
    assert pipeline.cache is not None
    assert isinstance(pipeline.cache, LRUCache)


@pytest.mark.parametrize("cache_type", ["simple", "lru", "hybrid", "disk"])
def test_cache_with_map(cache_type, tmp_path: Path) -> None:
    calls = {"f": 0, "g": 0, "h": 0}

    @pipefunc(
        output_name="c",
        defaults={"b": 1},
        cache=True,
        mapspec="a[i] -> c[i]",
    )
    def f(a, b):
        calls["f"] += 1
        return a + b

    @pipefunc(output_name="d", cache=True)
    def g(b, c):
        calls["g"] += 1
        return b + sum(c)

    @pipefunc(output_name="e", cache=False)
    def h(d):
        calls["h"] += 1
        return d

    cache_kwargs: dict[str, Any]
    if cache_type == "disk":
        cache_kwargs = {"cache_dir": tmp_path}
    elif cache_type in ("lru", "hybrid"):
        cache_kwargs = {"shared": False}
    else:
        cache_kwargs = {}
    pipeline = Pipeline([f, g, h], cache_type=cache_type, cache_kwargs=cache_kwargs)
    a = [1, 2, 3]
    for i in range(3):
        result = pipeline.map(inputs={"a": a}, parallel=False, storage="dict")
        assert result["d"].output == 10
        assert calls == {"f": len(a), "g": 1, "h": i + 1}
    for i in range(3):
        # Call with different arguments
        result = pipeline.map(inputs={"a": a, "b": 2}, parallel=False, storage="dict")
        assert result["d"].output == 14
        assert calls == {"f": 2 * len(a), "g": 2, "h": i + 4}


def test_cache_with_custom__pipefunc_hash__() -> None:
    counter = {"call": 0}

    class MyCallable:
        def __init__(self, value: int):
            self.value = value

        def __call__(self, x: int) -> int:
            counter["call"] += 1
            return self.value + x

        def __pipefunc_hash__(self) -> str:
            return str(self.value)

    func = MyCallable(1)
    assert type(func).__name__
    pfunc = PipeFunc(func, "out", cache=True)
    pipeline = Pipeline([pfunc], cache_type="simple")
    assert counter["call"] == 0
    pipeline(x=1)
    assert counter["call"] == 1
    pipeline(x=1)
    assert counter["call"] == 1
    pipeline.map(inputs={"x": 1}, parallel=False, storage="dict")
    # Map uses different cache key
    assert counter["call"] == 2
    pipeline.map(inputs={"x": 1}, parallel=False, storage="dict")
    assert counter["call"] == 2

    assert pfunc._cache_id == "out-1"


def _make_versioned_pipeline(version: int, cache_dir: Path) -> Pipeline:
    if version == 1:

        @pipefunc(output_name="c", cache=True)
        def f(a):
            return a + 1

    else:

        @pipefunc(output_name="c", cache=True)
        def f(a):
            return a + 2

    return Pipeline(
        [f],
        cache_type="disk",
        cache_kwargs={"cache_dir": cache_dir, "with_lru_cache": False},
    )


def test_disk_cache_invalidated_when_function_changes(tmp_path: Path) -> None:
    """Editing a function must invalidate its cached results (issue #964)."""
    p1 = _make_versioned_pipeline(1, tmp_path)
    assert p1.run(kwargs={"a": 1}) == 2

    # "Edit" the function (same name, same output_name, different body),
    # as happens when re-running an edited notebook cell.
    p2 = _make_versioned_pipeline(2, tmp_path)
    assert p2.run(kwargs={"a": 1}) == 3  # stale cache would return 2

    # The original version's entry is still valid.
    p1b = _make_versioned_pipeline(1, tmp_path)
    assert p1b.run(kwargs={"a": 1}) == 2


def test_cache_id_stable_for_identical_source() -> None:
    def make() -> PipeFunc:
        @pipefunc(output_name="c", cache=True)
        def f(a):
            return a + 1

        return f

    assert make()._cache_id == make()._cache_id


def test_cache_id_warns_when_unfingerprintable(monkeypatch: pytest.MonkeyPatch) -> None:
    from pipefunc import _pipefunc as pipefunc_module

    monkeypatch.setattr(pipefunc_module, "compute_function_hash", lambda _: None)

    @pipefunc(output_name="c", cache=True)
    def f(a):
        return a

    with pytest.warns(UserWarning, match="Cannot fingerprint"):
        assert f._cache_id == "c"


def test_nested_pipefunc_cache_id_tracks_children() -> None:
    from pipefunc import NestedPipeFunc

    def make(version: int) -> NestedPipeFunc:
        if version == 1:

            @pipefunc(output_name="c")
            def f(a):
                return a + 1

        else:

            @pipefunc(output_name="c")
            def f(a):
                return a + 2

        @pipefunc(output_name="d")
        def g(c):
            return 2 * c

        return NestedPipeFunc([f, g], output_name="d")

    assert make(1)._cache_id == make(1)._cache_id
    assert make(1)._cache_id != make(2)._cache_id
