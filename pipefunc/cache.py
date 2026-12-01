"""Provides `pipefunc.cache` module with cache classes for memoization and caching."""

from __future__ import annotations

import abc
import array
import collections
import functools
import hashlib
import inspect
import math
import pickle
import sys
import time
import types
import warnings
from contextlib import nullcontext, suppress
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from itertools import pairwise, repeat
from multiprocessing import Manager
from operator import is_, itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import cloudpickle
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Hashable, Iterable
    from multiprocessing.managers import DictProxy, ListProxy, SyncManager
    from types import ModuleType


def compute_function_hash(func: Callable[..., Any]) -> str | None:
    """Compute a short hash that fingerprints a callable's implementation.

    Used in cache keys so that editing a function invalidates its cached
    results (e.g., when redefining a function in a Jupyter notebook or when
    using a persistent `DiskCache` across sessions).

    The fingerprint is derived from, in order of preference:

    1. The source code (``inspect.getsource``) of the callable.
    2. The code object's bytecode, constants, and names (when no source is
       available, e.g., for ``exec``-defined functions).
    3. For callable class instances, the class is fingerprinted instead. Note
       that instance *state* is not included; use ``__pipefunc_hash__`` for
       stateful callables.

    `functools.partial` objects are unwrapped and their bound arguments are
    folded into the hash.

    Returns ``None`` if no fingerprint can be computed (e.g., for builtins).
    """
    parts: list[str] = []
    while isinstance(func, functools.partial):
        parts.append(repr((func.args, sorted(func.keywords.items()))))
        func = func.func
    fingerprint = _fingerprint_callable(func)
    if fingerprint is None:
        return None
    parts.append(fingerprint)
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def _fingerprint_callable(obj: Any) -> str | None:
    with suppress(Exception):
        return inspect.getsource(obj)
    code = getattr(obj, "__code__", None)
    if code is not None:
        return repr(
            (
                _code_repr(code),
                getattr(obj, "__defaults__", None),
                getattr(obj, "__kwdefaults__", None),
            ),
        )
    if callable(obj) and not inspect.isroutine(obj) and not inspect.isclass(obj):
        # A callable class instance: fingerprint its class.
        return _fingerprint_callable(type(obj))
    return None


def _code_repr(code: types.CodeType) -> str:
    # `repr` of a code object contains its memory address, so expand nested
    # code objects (e.g., of inner functions and comprehensions) recursively.
    consts = tuple(
        _code_repr(c) if isinstance(c, types.CodeType) else repr(c) for c in code.co_consts
    )
    return repr((code.co_code, consts, code.co_names))


def _try_deepcopy(value: Any) -> Any:
    """Deep copy ``value``, falling back to the original object if copying fails.

    Caches that keep values in regular (non-shared) memory return the *same*
    object on every hit. Without a copy, mutating a returned value (or the
    value after it was stored) silently corrupts the cache entry.
    """
    try:
        return deepcopy(value)
    except Exception as e:  # noqa: BLE001  # pragma: no cover
        warnings.warn(
            f"Cannot deepcopy cached value of type `{type(value).__name__}` ({e!r});"
            " using the original object instead. Mutating it will affect the cache.",
            UserWarning,
            stacklevel=3,
        )
        return value


class _CacheBase(abc.ABC):
    @abc.abstractmethod
    def get(self, key: Hashable) -> Any:
        raise NotImplementedError

    @abc.abstractmethod
    def put(self, key: Hashable, value: Any) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def __contains__(self, key: Hashable) -> bool:
        raise NotImplementedError

    @abc.abstractmethod
    def __len__(self) -> int:
        raise NotImplementedError

    @abc.abstractmethod
    def clear(self) -> None:
        raise NotImplementedError


class HybridCache(_CacheBase):
    """A hybrid cache implementation.

    This uses a combination of Least Frequently Used (LFU) and
    Least Computationally Expensive (LCE) strategies for invalidating cache entries.

    The cache invalidation strategy calculates a score for each entry based on its
    access frequency and computation duration. The entry with the lowest score will
    be invalidated when the cache reaches its maximum size.

    Attributes
    ----------
    max_size
        The maximum number of entries the cache can store.
    access_weight
        The weight given to the access frequency in the score calculation.
    duration_weight
        The weight given to the computation duration in the score calculation.
    allow_cloudpickle
        Use cloudpickle for storing the data in memory if using shared memory.
    shared
        Whether the cache should be shared between multiple processes.
    copy
        Whether to store and return deep copies of the values when the cache is
        not shared (a shared cache already (de)serializes the values, which has
        the same effect). This prevents mutations of returned values (or of the
        original object after storing) from leaking into the cache. Set to
        ``False`` to avoid the copy overhead for large values that are never mutated.

    """

    def __init__(
        self,
        max_size: int = 128,
        access_weight: float = 0.5,
        duration_weight: float = 0.5,
        *,
        allow_cloudpickle: bool = True,
        shared: bool = True,
        copy: bool = True,
    ) -> None:
        """Initialize the HybridCache instance."""
        if shared:
            manager = Manager()
            self._cache_dict = manager.dict()
            self._access_counts = manager.dict()
            self._computation_durations = manager.dict()
            self._cache_lock = manager.Lock()
        else:
            self._cache_dict = {}  # type: ignore[assignment]
            self._access_counts = {}  # type: ignore[assignment]
            self._computation_durations = {}  # type: ignore[assignment]
            self._cache_lock = nullcontext()  # type: ignore[assignment]
        self.max_size: int = max_size
        self.access_weight: float = access_weight
        self.duration_weight: float = duration_weight
        self.shared: bool = shared
        self._allow_cloudpickle: bool = allow_cloudpickle
        self._copy: bool = copy

    @property
    def cache(self) -> dict[Hashable, Any]:
        """Return the cache entries."""
        if not self.shared:
            assert isinstance(self._cache_dict, dict)
            return self._cache_dict
        with self._cache_lock:
            return {k: _maybe_load(v, self._allow_cloudpickle) for k, v in self._cache_dict.items()}

    @property
    def access_counts(self) -> dict[Hashable, int]:
        """Return the access counts of the cache entries."""
        if not self.shared:
            assert isinstance(self._access_counts, dict)
            return self._access_counts
        with self._cache_lock:
            return dict(self._access_counts.items())

    @property
    def computation_durations(self) -> dict[Hashable, float]:
        """Return the computation durations of the cache entries."""
        if not self.shared:
            assert isinstance(self._computation_durations, dict)
            return self._computation_durations
        with self._cache_lock:
            return dict(self._computation_durations.items())

    def get(self, key: Hashable) -> Any | None:
        """Retrieve a value from the cache by its key.

        If the key is present in the cache, its access count is incremented.

        Parameters
        ----------
        key
            The key associated with the value in the cache.

        Returns
        -------
            The value associated with the key if the key is present in the cache,
            otherwise None.

        """
        if key not in self._cache_dict:
            return None
        with self._cache_lock:
            self._access_counts[key] += 1
        value = self._cache_dict[key]
        if self._allow_cloudpickle and self.shared:
            value = cloudpickle.loads(value)
        elif not self.shared and self._copy:
            # A shared cache returns a fresh copy via the manager proxy already.
            value = _try_deepcopy(value)
        return value

    def put(self, key: Hashable, value: Any, duration: float) -> None:  # type: ignore[override]
        """Add a value to the cache with its associated key and computation duration.

        If the cache is full, the entry with the lowest score based on the access
        frequency and computation duration will be invalidated.

        Parameters
        ----------
        key
            The key associated with the value.
        value
            The value to store in the cache.
        duration
            The duration of the computation that generated the value.

        """
        if self._allow_cloudpickle and self.shared:
            value = cloudpickle.dumps(value)
        elif not self.shared and self._copy:
            value = _try_deepcopy(value)
        with self._cache_lock:
            if len(self._cache_dict) >= self.max_size:
                self._expire()
            self._cache_dict[key] = value
            self._access_counts[key] = 1
            self._computation_durations[key] = duration

    def _expire(self) -> None:
        """Invalidate the entry with the lowest score based on the access frequency."""
        # Calculate normalized access frequencies and computation durations
        total_access_count = sum(self._access_counts.values())
        total_duration = sum(self._computation_durations.values())
        normalized_access_counts = {
            k: v / total_access_count for k, v in self._access_counts.items()
        }
        normalized_durations = {
            k: v / total_duration for k, v in self._computation_durations.items()
        }

        # Calculate scores using a weighted sum
        scores = {
            k: self.access_weight * normalized_access_counts[k]
            + self.duration_weight * normalized_durations[k]
            for k in self._access_counts
        }

        # Find the key with the lowest score
        lowest_score_key = min(scores, key=lambda k: scores[k])
        del self._cache_dict[lowest_score_key]
        del self._access_counts[lowest_score_key]
        del self._computation_durations[lowest_score_key]

    def clear(self) -> None:
        """Clear the cache."""
        with self._cache_lock:
            self._cache_dict.clear()
            self._access_counts.clear()
            self._computation_durations.clear()

    def __contains__(self, key: Hashable) -> bool:
        """Check if a key is present in the cache.

        Parameters
        ----------
        key
            The key to check for in the cache.

        Returns
        -------
            True if the key is present in the cache, otherwise False.

        """
        return key in self._cache_dict

    def __str__(self) -> str:
        """Return a string representation of the HybridCache.

        The string representation includes information about the cache, access counts,
        and computation durations for each key.

        Returns
        -------
            A string representation of the HybridCache.

        """
        cache_str = f"Cache: {self._cache_dict}\n"
        access_counts_str = f"Access Counts: {self._access_counts}\n"
        computation_durations_str = f"Computation Durations: {self._computation_durations}\n"
        return cache_str + access_counts_str + computation_durations_str

    def __len__(self) -> int:
        """Return the number of entries in the cache."""
        return len(self._cache_dict)

    def __getstate__(self) -> dict[str, Any]:
        """Prepare the object for pickling."""
        state = self.__dict__.copy()

        if self.shared:
            # Convert shared structures to regular ones
            state["_cache_dict"] = _dict_to_regular(self._cache_dict)
            state["_access_counts"] = _dict_to_regular(self._access_counts)
            state["_computation_durations"] = _dict_to_regular(self._computation_durations)
            # Remove unpicklable lock
            state.pop("_cache_lock", None)

        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the object after unpickling."""
        self.__dict__.update(state)
        if not self.shared:
            return
        manager = Manager()
        self._cache_dict = _create_shared_dict(manager, self._cache_dict)  # type: ignore[arg-type]
        self._access_counts = _create_shared_dict(manager, self._access_counts)  # type: ignore[arg-type]
        self._computation_durations = _create_shared_dict(manager, self._computation_durations)  # type: ignore[arg-type]
        self._cache_lock = manager.Lock()


def _maybe_load(value: bytes | str, allow_cloudpickle: bool) -> Any:
    return cloudpickle.loads(value) if allow_cloudpickle else value


class LRUCache(_CacheBase):
    """A shared memory LRU cache implementation.

    Parameters
    ----------
    max_size
        Cache size of the LRU cache, by default 128.
    allow_cloudpickle
        Use cloudpickle for storing the data in memory if using shared memory.
    shared
        Whether the cache should be shared between multiple processes.
    copy
        Whether to store and return deep copies of the values when the cache is
        not shared (a shared cache already (de)serializes the values, which has
        the same effect). This prevents mutations of returned values (or of the
        original object after storing) from leaking into the cache. Set to
        ``False`` to avoid the copy overhead for large values that are never mutated.

    """

    def __init__(
        self,
        *,
        max_size: int = 128,
        allow_cloudpickle: bool = True,
        shared: bool = True,
        copy: bool = True,
    ) -> None:
        """Initialize the cache."""
        self.max_size = max_size
        self.shared = shared
        self._allow_cloudpickle = allow_cloudpickle
        self._copy = copy
        if max_size == 0:  # pragma: no cover
            msg = "max_size must be greater than 0"
            raise ValueError(msg)
        if shared:
            manager = Manager()
            self._cache_dict = manager.dict()
            self._cache_queue = manager.list()
            self._cache_lock = manager.Lock()
        else:
            self._cache_dict = {}  # type: ignore[assignment]
            self._cache_queue = []  # type: ignore[assignment]
            self._cache_lock = nullcontext()  # type: ignore[assignment]

    def get(self, key: Hashable) -> Any:
        """Get a value from the cache by key."""
        if key not in self._cache_dict:
            return None
        with self._cache_lock:
            value = self._cache_dict[key]
            # Move key to back of queue
            self._cache_queue.remove(key)
            self._cache_queue.append(key)
        if self._allow_cloudpickle and self.shared:
            return cloudpickle.loads(value)
        if not self.shared and self._copy:
            # A shared cache returns a fresh copy via the manager proxy already.
            return _try_deepcopy(value)
        return value

    def put(self, key: Hashable, value: Any) -> None:
        """Insert a key value pair into the cache."""
        if self._allow_cloudpickle and self.shared:
            value = cloudpickle.dumps(value)
        elif not self.shared and self._copy:
            value = _try_deepcopy(value)
        with self._cache_lock:
            self._cache_dict[key] = value
            cache_size = len(self._cache_queue)
            if cache_size < self.max_size:
                self._cache_queue.append(key)
            else:
                key_to_evict = self._cache_queue.pop(0)
                self._cache_dict.pop(key_to_evict)
                self._cache_queue.append(key)

    def __contains__(self, key: Hashable) -> bool:
        """Check if a key is present in the cache."""
        return key in self._cache_dict

    @property
    def cache(self) -> dict:
        """Returns a copy of the cache."""
        if not self.shared:
            assert isinstance(self._cache_dict, dict)
            return self._cache_dict
        with self._cache_lock:
            return {k: _maybe_load(v, self._allow_cloudpickle) for k, v in self._cache_dict.items()}

    def __len__(self) -> int:
        """Return the number of entries in the cache."""
        return len(self._cache_dict)

    def clear(self) -> None:
        """Clear the cache."""
        with self._cache_lock:
            keys = list(self._cache_dict.keys())
            for key in keys:
                del self._cache_dict[key]
            del self._cache_queue[:]

    def __getstate__(self) -> dict[str, Any]:
        """Prepare the object for pickling."""
        state = self.__dict__.copy()

        if self.shared:
            # Convert shared structures to regular ones
            state["_cache_dict"] = _dict_to_regular(self._cache_dict)
            state["_cache_queue"] = _list_to_regular(self._cache_queue)
            # Remove unpicklable lock
            state.pop("_cache_lock", None)

        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the object after unpickling."""
        self.__dict__.update(state)
        if not self.shared:
            return
        manager = Manager()
        self._cache_dict = _create_shared_dict(manager, self._cache_dict)  # type: ignore[arg-type]
        self._cache_queue = _create_shared_list(manager, self._cache_queue)  # type: ignore[arg-type]
        self._cache_lock = manager.Lock()


class SimpleCache(_CacheBase):
    """A simple cache without any eviction strategy.

    Parameters
    ----------
    copy
        Whether to store and return deep copies of the values. This prevents
        mutations of returned values (or of the original object after storing)
        from leaking into the cache. Set to ``False`` to avoid the copy overhead
        for large values that are never mutated.

    """

    def __init__(self, *, copy: bool = True) -> None:
        """Initialize the cache."""
        self._cache_dict: dict[Hashable, Any] = {}
        self._copy = copy

    def get(self, key: Hashable) -> Any:
        """Get a value from the cache by key."""
        value = self._cache_dict.get(key)
        return _try_deepcopy(value) if self._copy else value

    def put(self, key: Hashable, value: Any) -> None:
        """Insert a key value pair into the cache."""
        self._cache_dict[key] = _try_deepcopy(value) if self._copy else value

    def __contains__(self, key: Hashable) -> bool:
        """Check if a key is present in the cache."""
        return key in self._cache_dict

    @property
    def cache(self) -> dict:
        """Returns a copy of the cache."""
        return self._cache_dict

    def __len__(self) -> int:
        """Return the number of entries in the cache."""
        return len(self._cache_dict)

    def clear(self) -> None:
        """Clear the cache."""
        keys = list(self._cache_dict.keys())
        for key in keys:
            del self._cache_dict[key]


class DiskCache(_CacheBase):
    """Disk cache implementation using pickle or cloudpickle for serialization.

    Parameters
    ----------
    cache_dir
        The directory where the cache files are stored.
    max_size
        The maximum number of cache files to store. If None, no limit is set.
    use_cloudpickle
        Use cloudpickle for storing the data in memory.
    with_lru_cache
        Use an in-memory LRU cache to prevent reading from disk too often.
    lru_cache_size
        The maximum size of the in-memory LRU cache. Only used if with_lru_cache is True.
    lru_shared
        Whether the in-memory LRU cache should be shared between multiple processes.
    permissions
        The file permissions to set for the cache files.
        If None, the default permissions are used.
        Some examples:

            - 0o660 (read/write for owner and group, no access for others)
            - 0o644 (read/write for owner, read-only for group and others)
            - 0o777 (read/write/execute for everyone - generally not recommended)
            - 0o600 (read/write for owner, no access for group and others)
            - None (use the system's default umask)

    """

    def __init__(
        self,
        cache_dir: str | Path,
        max_size: int | None = None,
        *,
        use_cloudpickle: bool = True,
        with_lru_cache: bool = True,
        lru_cache_size: int = 128,
        lru_shared: bool = True,
        permissions: int | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_size = max_size
        self.use_cloudpickle = use_cloudpickle
        self.with_lru_cache = with_lru_cache
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.permissions = permissions

        if self.with_lru_cache:
            self.lru_cache = LRUCache(
                max_size=lru_cache_size,
                allow_cloudpickle=use_cloudpickle,
                shared=lru_shared,
            )

    def _get_file_path(self, key: Hashable) -> Path:
        key_hash = _pickle_key(key)
        return self.cache_dir / f"{key_hash}.pkl"

    def get(self, key: Hashable) -> Any:
        """Get a value from the cache by key."""
        if self.with_lru_cache and key in self.lru_cache:
            return self.lru_cache.get(key)

        file_path = self._get_file_path(key)
        if file_path.exists():
            with file_path.open("rb") as f:
                value = (
                    cloudpickle.load(f) if self.use_cloudpickle else pickle.load(f)  # noqa: S301
                )
            if self.with_lru_cache:
                self.lru_cache.put(key, value)
            return value
        return None

    def put(self, key: Hashable, value: Any) -> None:
        """Insert a key value pair into the cache."""
        file_path = self._get_file_path(key)
        with file_path.open("wb") as f:
            if self.use_cloudpickle:
                cloudpickle.dump(value, f)
            else:
                pickle.dump(value, f)
        if self.permissions is not None:
            file_path.chmod(self.permissions)  # Set permissions after writing

        if self.with_lru_cache:
            self.lru_cache.put(key, value)
        self._evict_if_needed()

    def _all_files(self) -> list[Path]:
        return list(self.cache_dir.glob("*.pkl"))

    def _evict_if_needed(self) -> None:
        if self.max_size is not None:
            files = self._all_files()
            for _ in range(len(files) - self.max_size):
                oldest_file = min(files, key=lambda f: f.stat().st_ctime_ns)
                try:
                    oldest_file.unlink()
                except PermissionError:  # pragma: no cover
                    warnings.warn(
                        f"Permission denied when trying to delete {oldest_file}.",
                        RuntimeWarning,
                        stacklevel=2,
                    )

    def __contains__(self, key: Hashable) -> bool:
        """Check if a key is present in the cache."""
        if self.with_lru_cache and key in self.lru_cache:
            return True
        file_path = self._get_file_path(key)
        return file_path.exists()

    def __len__(self) -> int:
        """Return the number of cache files."""
        files = self._all_files()
        return len(files)

    def clear(self) -> None:
        """Clear the cache by deleting all cache files."""
        for file_path in self._all_files():
            with suppress(PermissionError, FileNotFoundError):
                file_path.unlink()
        if self.with_lru_cache:
            self.lru_cache.clear()

    @property
    def cache(self) -> dict:
        """Returns a copy of the cache, but only if with_lru_cache is True."""
        if not self.with_lru_cache:  # pragma: no cover
            msg = "LRU cache is not enabled."
            raise AttributeError(msg)
        return self.lru_cache.cache

    @property
    def shared(self) -> bool:
        """Return whether the cache is shared."""
        return self.lru_cache.shared if self.with_lru_cache else True


_SORTING_FROZENSET_IDS: ContextVar[tuple[int, ...]] = ContextVar(
    "_SORTING_FROZENSET_IDS",
    default=(),
)


class _CacheKeyPickler(pickle.Pickler):
    def __init__(self, buffer: BytesIO) -> None:
        super().__init__(buffer, protocol=pickle.HIGHEST_PROTOCOL)
        self._frozenset_cache: dict[int, tuple[frozenset[Any], tuple[Any, ...]]] = {}

    def persistent_id(self, obj: Any) -> tuple | None:
        """Sort frozensets without altering the pickle stream for other objects."""
        if type(obj) is not frozenset:
            return None
        obj_id = id(obj)
        if (cached := self._frozenset_cache.get(obj_id)) is not None:
            return cached[1]
        sorting = _SORTING_FROZENSET_IDS.get()
        if obj_id in sorting:
            # An opaque sort key points back to this frozenset. Let pickle handle the cycle.
            return None
        token = _SORTING_FROZENSET_IDS.set((*sorting, obj_id))
        try:
            canonical = tuple(_canonical_sort(obj))
        finally:
            _SORTING_FROZENSET_IDS.reset(token)
        # Keep the original alive and let pickle memoize the canonical tuple.
        self._frozenset_cache[obj_id] = (obj, canonical)
        return canonical


def _pickle_key_bytes(obj: Any) -> bytes:
    buffer = BytesIO()
    _CacheKeyPickler(buffer).dump(obj)
    return buffer.getvalue()


def _pickle_key(obj: Any) -> str:
    return hashlib.md5(_pickle_key_bytes(obj)).hexdigest()  # noqa: S324


def _cloudpickle_key(obj: Any) -> str:
    data = cloudpickle.dumps(obj)
    return hashlib.md5(data).hexdigest()  # noqa: S324


def memoize(
    cache: HybridCache | LRUCache | SimpleCache | DiskCache | None = None,
    key_func: Callable[..., Hashable] | None = None,
    *,
    fallback_to_pickle: bool = True,
    unhashable_action: Literal["error", "warning", "ignore"] = "error",
) -> Callable:
    """A flexible memoization decorator that works with different cache types.

    Parameters
    ----------
    cache
        An instance of a cache class (_CacheBase). If None, a SimpleCache is used.
    key_func
        A function to generate cache keys. If None, the default key generation which
        attempts to make all arguments hashable.
    fallback_to_pickle
        If ``True``, unhashable objects will be pickled to bytes using `cloudpickle` as a last resort.
        If ``False``, an exception will be raised for unhashable objects.
        Only used if ``key_func`` is None.
    unhashable_action
        Determines the behavior when encountering unhashable objects:
        - "error": Raise an UnhashableError (default).
        - "warning": Log a warning and skip caching for that call.
        - "ignore": Silently skip caching for that call.
        Only used if ``key_func`` is None.

    Returns
    -------
    Decorated function with memoization.

    Raises
    ------
    UnhashableError
        If the object cannot be made hashable and ``fallback_to_pickle`` is ``False``.

    Notes
    -----
    This function creates a hashable representation of both positional and keyword
    arguments, allowing for effective caching of function calls with various
    argument types.

    """
    if cache is None:
        cache = SimpleCache()

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if key_func:
                key = key_func(*args, **kwargs)
            else:
                key = try_to_hashable(  # type: ignore[assignment]
                    (args, kwargs),
                    fallback_to_pickle,
                    unhashable_action,
                    func.__name__,
                )
                if key is UnhashableError:
                    return func(*args, **kwargs)

            if key in cache:
                return cache.get(key)

            if isinstance(cache, HybridCache):
                t_start = time.monotonic()
            result = func(*args, **kwargs)
            if isinstance(cache, HybridCache):
                # For HybridCache, we need to provide a duration
                # Here, we're using a default duration of 1.0
                cache.put(key, result, time.monotonic() - t_start)
            else:
                cache.put(key, result)
            return result

        wrapper.cache = cache  # type: ignore[attr-defined]
        return wrapper

    return decorator


def try_to_hashable(
    obj: Any,
    fallback_to_pickle: bool = True,  # noqa: FBT002
    unhashable_action: Literal["error", "warning", "ignore"] = "error",
    where: str = "function",
) -> Hashable | type[UnhashableError]:
    """Try to convert an object to a hashable representation.

    Wrapper around ``to_hashable`` that allows for different actions when encountering
    unhashable objects.

    Parameters
    ----------
    obj
        The object to convert.
    fallback_to_pickle
        If ``True``, unhashable objects will be pickled to bytes using `cloudpickle` as a last resort.
        If ``False``, an exception will be raised for unhashable objects.
    unhashable_action
        Determines the behavior when encountering unhashable objects:
        - ``"error"``: Raise an `UnhashableError` (default).
        - ``"warning"``: Log a warning and skip caching for that call.
        - ``"ignore"``: Silently skip caching for that call. Returns `UnhashableError`.
    where
        The location where the unhashable object was encountered.
        Used for warning or error messages.

    Returns
    -------
        A hashable representation of the input object.

    Raises
    ------
    UnhashableError
        If the object cannot be made hashable and ``fallback_to_pickle`` is ``False``.

    Notes
    -----
    This function attempts to create a hashable representation of any input object.
    It handles most built-in Python types and some common third-party types like
    numpy arrays and pandas Series/DataFrames.

    """
    try:
        return to_hashable(obj, fallback_to_pickle=fallback_to_pickle)
    except UnhashableError:
        if unhashable_action == "error":
            raise
        if unhashable_action == "warning":
            warnings.warn(
                f"Unhashable arguments in '{where}'. Skipping cache.",
                UserWarning,
                stacklevel=3,
            )
        return UnhashableError


_T = TypeVar("_T")
_ATOMIC_TYPE_IDS = frozenset(map(id, (int, float, complex, str, bytes, bool, type(None))))


def _opaque_sort_key(obj: Any) -> tuple[str, int, bytes | str]:
    cls = type(obj)
    type_tag = f"{cls.__module__}.{cls.__qualname__}"
    with suppress(Exception):
        return type_tag, 0, _pickle_key_bytes(obj)
    with suppress(Exception):
        return type_tag, 1, cloudpickle.dumps(obj)
    with suppress(Exception):
        return type_tag, 2, repr(obj)
    return type_tag, 3, ""


def _nan_sort_key(value: float) -> tuple[bool, float]:
    return (True, 0) if math.isnan(value) else (False, value)


def _canonical_sort_key(obj: Any) -> tuple:  # noqa: PLR0911
    if obj is None:
        return (0,)
    if isinstance(obj, int):
        return (1, False, int(obj))
    if isinstance(obj, float):
        return (1, *_nan_sort_key(float(obj)))
    if isinstance(obj, complex):
        return (2, _nan_sort_key(obj.real), _nan_sort_key(obj.imag))
    if isinstance(obj, str):
        return (3, obj)
    if isinstance(obj, bytes):
        return (4, obj)
    if isinstance(obj, tuple):
        return (5, tuple(map(_canonical_sort_key, obj)))
    if isinstance(obj, frozenset):
        return (6, tuple(sorted(map(_canonical_sort_key, obj))))
    return (7, _opaque_sort_key(obj))


def _has_native_order(items: Collection) -> bool:
    first_type = type(next(iter(items), None))
    return (first_type is int or first_type is str or first_type is bytes) and all(
        map(is_, map(type, items), repeat(first_type)),
    )


def _canonical_sort(items: Iterable[_T], key: Callable[[_T], Any] | None = None) -> list[_T]:
    items = list(items)
    with suppress(Exception):
        ordered = sorted(items, key=key)  # type: ignore[type-var, arg-type]
        keys: list[Any] = ordered if key is None else list(map(key, ordered))
        # sorted() can succeed for a partial order without actually canonicalizing it.
        if _has_native_order(keys) or all(a < b or a == b for a, b in pairwise(keys)):
            return ordered
    if key is None:
        return sorted(items, key=_canonical_sort_key)
    return sorted(items, key=lambda item: _canonical_sort_key(key(item)))


def _all_atomic(items: Iterable) -> bool:
    # Type identity avoids calling an arbitrary metaclass's hash or equality methods.
    return all(map(_ATOMIC_TYPE_IDS.__contains__, map(id, map(type, items))))


def _hashable_iterable(iterable: Iterable, fallback_to_pickle: bool) -> tuple:
    return tuple(to_hashable(item, fallback_to_pickle) for item in iterable)


def _hashable_mapping(
    mapping: dict,
    fallback_to_pickle: bool,
    *,
    sort: bool = False,
) -> tuple:
    items = mapping.items()
    key = itemgetter(0)
    if _has_native_order(mapping) and _all_atomic(mapping.values()):
        return tuple(sorted(items, key=key) if sort else items)
    ordered = _canonical_sort(items, key=key) if sort else items
    return tuple(
        (to_hashable(k, fallback_to_pickle), to_hashable(v, fallback_to_pickle)) for k, v in ordered
    )


# Unique string added to hashable representations to avoid hash collisions
_HASH_MARKER = "__CONVERTED__"


@dataclass(frozen=True, slots=True)
class _TaggedKey:
    # A non-sequence prevents NumPy from broadcasting equality against the key.
    kind: str
    payload: Any = None


_FLOAT_NAN_KEY = _TaggedKey("float.nan")
_PANDAS_NA_KEY = _TaggedKey("pandas.NA")
_PANDAS_NAT_KEY = _TaggedKey("pandas.NaT")


def _normalize_hashable_tuple(obj: tuple, fallback_to_pickle: bool) -> tuple:
    if _all_atomic(obj):
        return obj
    parts = _hashable_iterable(obj, fallback_to_pickle)
    if all(map(is_, parts, obj)):
        return obj
    if hasattr(obj, "_make"):
        return obj._make(parts)
    if type(obj) is tuple:
        return parts
    return (_HASH_MARKER, type(obj), parts)


def _hashable_missing_value(  # noqa: PLR0911
    item: Any,
    fallback_to_pickle: bool,
    pandas: ModuleType | None,
) -> Any:
    tp = type(item)
    if tp is float:
        return item if item == item else _FLOAT_NAN_KEY  # noqa: PLR0124
    if id(tp) in _ATOMIC_TYPE_IDS and (tp is not complex or item == item):  # noqa: PLR0124
        return item
    if isinstance(item, np.inexact) and np.isnan(item):
        # Unlike float(), item() retains extra precision for long doubles.
        components = _nan_sort_key(item.real.item()), _nan_sort_key(item.imag.item())
        return _TaggedKey("numpy.nan", (tp, item.dtype.str, *components))
    if isinstance(item, complex) and (math.isnan(item.real) or math.isnan(item.imag)):
        components = _nan_sort_key(item.real), _nan_sort_key(item.imag)
        return _TaggedKey("complex.nan", components)
    if isinstance(item, float) and math.isnan(item):
        return _FLOAT_NAN_KEY
    if isinstance(item, np.datetime64 | np.timedelta64) and np.isnat(item):
        return _TaggedKey("numpy.NaT", (tp, item.dtype.str))
    if pandas is not None and item is pandas.NaT:
        return _PANDAS_NAT_KEY
    if isinstance(item, datetime) and item.tzinfo is not None:
        tz = item.tzinfo
        tz_cls = type(tz)
        tz_id: Any = getattr(tz, "key", None) or getattr(tz, "zone", None)
        if tz_id is None:
            try:
                hash(tz)
            except TypeError:
                tz_id = repr(tz)
            else:
                tz_id = tz
        return _TaggedKey(
            "tz_datetime",
            (
                tp,
                item.isoformat(),
                item.fold,
                tz_cls.__module__,
                tz_cls.__qualname__,
                tz_id,
                item.utcoffset(),
            ),
        )
    return to_hashable(item, fallback_to_pickle)


def _hashable_pandas_array(
    owner: Any,
    fallback_to_pickle: bool,
    pandas: ModuleType,
) -> tuple[tuple, tuple]:
    dtype = owner.dtype
    convert = _hashable_missing_value
    if isinstance(dtype, np.dtype) and dtype.kind == "O":
        # Object cells can retain NumPy scalars, whose equality broadcasts against sequences.
        convert = functools.partial(_hashable_array_value, tag_scalars=True)
    values = tuple(convert(item, fallback_to_pickle, pandas) for item in owner.to_list())
    return _hashable_pandas_dtype(dtype, fallback_to_pickle, pandas), values


def _hashable_pandas_dtype(dtype: Any, fallback_to_pickle: bool, pandas: ModuleType) -> tuple:
    if isinstance(dtype, np.dtype):
        return ("np.dtype", _hashable_numpy_dtype(dtype, fallback_to_pickle))
    if isinstance(dtype, pandas.CategoricalDtype):
        return (
            "CategoricalDtype",
            _hashable_pandas_index(dtype.categories, fallback_to_pickle, pandas),
            dtype.ordered,
        )
    return type(dtype).__qualname__, repr(dtype)


def _hashable_pandas_index(index: Any, fallback_to_pickle: bool, pandas: ModuleType) -> tuple:
    if isinstance(index, pandas.RangeIndex):
        return (
            "RangeIndex",
            to_hashable(index.name, fallback_to_pickle),
            index.start,
            index.stop,
            index.step,
        )
    if isinstance(index, pandas.MultiIndex):
        return (
            "MultiIndex",
            _hashable_iterable(index.names, fallback_to_pickle),
            tuple(
                _hashable_pandas_index(level, fallback_to_pickle, pandas) for level in index.levels
            ),
            tuple(tuple(code.tolist()) for code in index.codes),
            index.sortorder,
        )
    freq = getattr(index, "freq", None)
    freq_key = to_hashable(freq, fallback_to_pickle)
    calendar = getattr(freq, "calendar", None)
    if calendar is not None:
        # Pandas offsets can omit an explicitly supplied calendar from equality and pickling.
        freq_key = (freq_key, tuple(calendar.weekmask.tolist()), tuple(calendar.holidays.tolist()))
    dtype, values = _hashable_pandas_array(index, fallback_to_pickle, pandas)
    return (
        type(index).__qualname__,
        to_hashable(index.name, fallback_to_pickle),
        dtype,
        freq_key,
        values,
    )


def _hashable_polars_series(series: Any, fallback_to_pickle: bool) -> tuple[str, str, Any]:
    return series.name, str(series.dtype), to_hashable(series.to_list(), fallback_to_pickle)


def _hashable_numpy_metadata(dtype: np.dtype[Any], fallback_to_pickle: bool) -> tuple | None:
    metadata = to_hashable(dict(dtype.metadata), fallback_to_pickle) if dtype.metadata else None
    children = None
    if dtype.subdtype is not None:
        children = _hashable_numpy_metadata(dtype.subdtype[0], fallback_to_pickle)
    elif dtype.names is not None:
        fields = dtype.fields
        assert fields is not None
        children = tuple(
            _hashable_numpy_metadata(fields[name][0], fallback_to_pickle) for name in dtype.names
        )
        if not any(children):
            children = None
    return (metadata, children) if metadata is not None or children is not None else None


def _hashable_numpy_dtype(dtype: np.dtype[Any], fallback_to_pickle: bool) -> str | tuple:
    if dtype.names is None and dtype.subdtype is None and not dtype.metadata:
        return dtype.str
    metadata = _hashable_numpy_metadata(dtype, fallback_to_pickle)
    return str(dtype) if metadata is None else (str(dtype), metadata)


def _hashable_array_value(
    item: Any,
    fallback_to_pickle: bool,
    pandas: ModuleType | None,
    *,
    tag_scalars: bool = False,
) -> Any:
    tp = type(item)
    if tp is tuple or tp is list:
        values = tuple(
            _hashable_array_value(value, fallback_to_pickle, pandas, tag_scalars=tag_scalars)
            for value in item
        )
        return values if tp is tuple else (_HASH_MARKER, list, values)
    if tp is np.ndarray:  # Structured subarray fields yield ndarrays from item().
        parts = _hashable_ndarray_parts(item, fallback_to_pickle, normalize_missing=True)
        return (_HASH_MARKER, tp, parts)
    value = _hashable_missing_value(item, fallback_to_pickle, pandas)
    if tag_scalars and isinstance(value, np.generic):
        return _TaggedKey("numpy.scalar", (type(value), value))
    return value


def _hashable_ndarray_parts(
    obj: np.ndarray,
    fallback_to_pickle: bool,
    *,
    normalize_missing: bool = False,
) -> tuple:
    unpack = obj.dtype.names is not None or obj.dtype.kind == "V"
    if unpack or (normalize_missing and obj.dtype.kind in "fcmMO"):
        pandas = sys.modules.get("pandas")
        values = (item.item() for item in obj.flat) if unpack else obj.flat
        items = tuple(_hashable_array_value(item, fallback_to_pickle, pandas) for item in values)
    elif obj.dtype.hasobject:
        items = _hashable_iterable(obj.flat, fallback_to_pickle)
    else:
        items = tuple(obj.flat)
    return obj.shape, _hashable_numpy_dtype(obj.dtype, fallback_to_pickle), items


def to_hashable(  # noqa: C901, PLR0911, PLR0912
    obj: Any,
    fallback_to_pickle: bool = True,  # noqa: FBT002
) -> Any:
    """Convert an object to a hashable representation for use as a cache key.

    Parameters
    ----------
    obj
        The object to convert.
    fallback_to_pickle
        If ``True``, unhashable objects will be pickled to bytes using `cloudpickle` as a last resort.
        If ``False``, an exception will be raised for unhashable objects.

    Returns
    -------
    A hashable representation of the input object.

    Raises
    ------
    UnhashableError
        If the object cannot be made hashable and fallback_to_pickle is False.

    Notes
    -----
    This function attempts to create a hashable representation of any input object.
    It handles most built-in Python types and some common third-party types like
    numpy arrays and pandas Series/DataFrames.

    """
    tp: type | str = type(obj)
    if id(tp) in _ATOMIC_TYPE_IDS:
        return obj

    m = _HASH_MARKER
    pandas = sys.modules.get("pandas")
    if pandas is not None and obj is pandas.NA:
        return _PANDAS_NA_KEY

    # A read-only structured scalar may pass hash() without encoding its dtype.
    if isinstance(obj, np.void):
        return (
            m,
            tp,
            (
                _hashable_numpy_dtype(obj.dtype, fallback_to_pickle),
                _hashable_array_value(obj.item(), fallback_to_pickle, pandas),
            ),
        )

    try:
        hash(obj)
    except Exception:  # noqa: BLE001, S110
        pass
    else:
        return _normalize_hashable_tuple(obj, fallback_to_pickle) if isinstance(obj, tuple) else obj

    try:
        hash(tp)
    except Exception:  # noqa: BLE001
        tp = tp.__name__  # type: ignore[union-attr]

    if isinstance(obj, collections.OrderedDict):
        return (m, tp, _hashable_mapping(obj, fallback_to_pickle))
    if isinstance(obj, collections.defaultdict):
        return (
            m,
            tp,
            (
                to_hashable(obj.default_factory, fallback_to_pickle),
                _hashable_mapping(obj, fallback_to_pickle, sort=True),
            ),
        )
    if isinstance(obj, dict):
        return (m, tp, _hashable_mapping(obj, fallback_to_pickle, sort=True))
    if isinstance(obj, set | frozenset):
        if _has_native_order(obj):
            return (m, tp, tuple(sorted(obj)))
        return (m, tp, _hashable_iterable(_canonical_sort(obj), fallback_to_pickle))
    if isinstance(obj, list | tuple):
        return (m, tp, _hashable_iterable(obj, fallback_to_pickle))
    if isinstance(obj, collections.deque):
        return (m, tp, (obj.maxlen, _hashable_iterable(obj, fallback_to_pickle)))
    if isinstance(obj, bytearray):
        return (m, tp, tuple(obj))
    if isinstance(obj, array.array):
        return (m, tp, (obj.typecode, tuple(obj)))

    if isinstance(obj, np.ma.MaskedArray):
        # The MaskedConstant singleton does not allow the fill_value property to initialize.
        fill = np.ma.default_fill_value(obj) if obj is np.ma.masked else obj.fill_value
        masked_parts = (
            _hashable_ndarray_parts(obj.data, fallback_to_pickle, normalize_missing=True),
            _hashable_ndarray_parts(np.ma.getmaskarray(obj), fallback_to_pickle),
            obj.hardmask,
            _hashable_missing_value(fill, fallback_to_pickle, pandas),
        )
        return (m, tp, masked_parts)
    if isinstance(obj, np.ndarray):
        return (m, tp, _hashable_ndarray_parts(obj, fallback_to_pickle))

    if pandas is not None:
        if isinstance(obj, pandas.Series):
            dtype, values = _hashable_pandas_array(obj, fallback_to_pickle, pandas)
            series_parts = (
                to_hashable(obj.name, fallback_to_pickle),
                dtype,
                _hashable_pandas_index(obj.index, fallback_to_pickle, pandas),
                values,
            )
            return (m, tp, series_parts)
        if isinstance(obj, pandas.DataFrame):
            columns = (obj.iloc[:, i] for i in range(len(obj.columns)))
            frame_parts = (
                _hashable_pandas_index(obj.index, fallback_to_pickle, pandas),
                _hashable_pandas_index(obj.columns, fallback_to_pickle, pandas),
                tuple(_hashable_pandas_array(col, fallback_to_pickle, pandas) for col in columns),
            )
            return (m, tp, frame_parts)

    polars = sys.modules.get("polars")
    if polars is not None:
        if isinstance(obj, polars.Series):
            return (m, tp, _hashable_polars_series(obj, fallback_to_pickle))
        if isinstance(obj, polars.DataFrame):
            return (m, tp, tuple(_hashable_polars_series(col, fallback_to_pickle) for col in obj))
        if isinstance(obj, polars.LazyFrame):
            # Hash the serialized query plan; collecting the data here would
            # defeat the purpose of using a LazyFrame.
            return (m, tp, obj.serialize())

    if fallback_to_pickle:
        try:
            return (m, tp, _cloudpickle_key(obj))
        except Exception as e:
            raise UnhashableError(obj) from e
    raise UnhashableError(obj)


class UnhashableError(TypeError):
    """Exception raised for objects that cannot be made hashable."""

    def __init__(self, obj: Any) -> None:
        self.obj = obj
        self.message = (
            f"Object of type {type(obj)} cannot be hashed using `pipefunc.cache.to_hashable`."
        )
        super().__init__(self.message)


# Helper functions for pickling
def _dict_to_regular(shared_dict: DictProxy) -> dict:
    """Convert a shared dictionary to a regular dictionary."""
    return dict(shared_dict.items())


def _list_to_regular(shared_list: ListProxy) -> list:
    """Convert a shared list to a regular list."""
    return list(shared_list)


def _create_shared_dict(manager: SyncManager, regular_dict: dict) -> DictProxy:
    """Create a shared dictionary and populate it."""
    shared_dict = manager.dict()
    shared_dict.update(regular_dict)
    return shared_dict


def _create_shared_list(manager: SyncManager, regular_list: list) -> ListProxy:
    """Create a shared list and populate it."""
    shared_list = manager.list()
    shared_list.extend(regular_list)
    return shared_list
