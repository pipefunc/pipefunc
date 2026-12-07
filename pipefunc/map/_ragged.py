"""Core ragged array types and layout utilities."""

from __future__ import annotations

import math
import os
import time
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np

from pipefunc.exceptions import ErrorSnapshot, PropagatedErrorSnapshot

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    import numpy.typing as npt

    from pipefunc._pipeline._types import OUTPUT_TYPE

    from ._mapspec import ArraySpec, MapSpec
    from ._types import ShapeTuple

_ERROR_TYPES = (ErrorSnapshot, PropagatedErrorSnapshot)


class RaggedLayout:
    """CSR offset layout shared by ragged arrays originating from the same source."""

    __slots__ = ("offsets", "parent_shape")

    def __init__(self, parent_shape: tuple[int, ...], offsets: npt.ArrayLike) -> None:
        shape = tuple(int(d) for d in parent_shape)
        raw = np.asarray(offsets)
        if not shape or any(d < 0 for d in shape):
            msg = f"Invalid `parent_shape`: {shape}."
            raise ValueError(msg)
        if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
            msg = "`offsets` must be a 1-D integer array."
            raise ValueError(msg)
        arr = np.array(raw, dtype=np.int64, copy=True)
        if len(arr) != math.prod(shape) + 1 or arr[0] != 0 or not bool(np.all(arr[1:] >= arr[:-1])):
            msg = f"Invalid `offsets` for `parent_shape={shape}`."
            raise ValueError(msg)
        arr.flags.writeable = False
        self.parent_shape: tuple[int, ...] = shape
        self.offsets: npt.NDArray[np.int64] = arr

    @classmethod
    def from_lengths(cls, parent_shape: tuple[int, ...], lengths: npt.ArrayLike) -> RaggedLayout:
        arr = np.asarray(lengths)
        if arr.size > 0 and not np.issubdtype(arr.dtype, np.integer):
            msg = f"`lengths` must contain integers, got dtype {arr.dtype}."
            raise TypeError(msg)
        int_lengths = arr.astype(np.int64, copy=False).ravel()
        expected = math.prod(parent_shape)
        if int_lengths.size != expected or np.any(int_lengths < 0):
            msg = f"Expected {expected} non-negative lengths for `parent_shape={parent_shape}`."
            raise ValueError(msg)
        offsets = np.zeros(int_lengths.size + 1, dtype=np.int64)
        np.cumsum(int_lengths, out=offsets[1:])
        return cls(parent_shape, offsets)

    @property
    def total(self) -> int:
        return int(self.offsets[-1])

    @property
    def lengths(self) -> npt.NDArray[np.int64]:
        return np.diff(self.offsets).reshape(self.parent_shape)

    def locate(self, index: int) -> tuple[int, int]:
        if not 0 <= index < self.total:
            msg = f"Flat index {index} out of range for total {self.total}."
            raise IndexError(msg)
        parent = int(np.searchsorted(self.offsets, index, side="right")) - 1
        return parent, index - int(self.offsets[parent])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.parent / f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp"
        try:
            with tmp.open("wb") as f:
                p_arr = np.asarray(self.parent_shape, dtype=np.int64)
                np.savez(f, parent_shape=p_arr, offsets=self.offsets)
            tmp.replace(path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: Path) -> RaggedLayout:
        with np.load(path) as data:
            return cls(data["parent_shape"], data["offsets"])

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RaggedLayout):
            return NotImplemented
        return self.parent_shape == other.parent_shape and bool(
            np.array_equal(self.offsets, other.offsets),
        )

    __hash__ = None  # type: ignore[assignment]

    def __deepcopy__(self, memo: dict[int, Any]) -> RaggedLayout:
        return self

    def __reduce__(self) -> tuple[Any, tuple[tuple[int, ...], npt.NDArray[np.int64]]]:
        return (RaggedLayout, (self.parent_shape, self.offsets))

    def __repr__(self) -> str:
        return f"RaggedLayout(parent_shape={self.parent_shape}, total={self.total})"


def _unwrap_masked(x: np.ndarray) -> np.ndarray:
    if isinstance(x, np.ma.MaskedArray):
        if np.ma.is_masked(x):
            msg = "Masked arrays with masked entries are not supported in ragged rows."
            raise ValueError(msg)
        return np.ma.getdata(x)
    return x


def _check_masked_items(obj: Any) -> None:
    if isinstance(obj, np.ma.MaskedArray):
        _unwrap_masked(obj)
    elif isinstance(obj, list | tuple):
        for item in obj:
            _check_masked_items(item)


def as_row(x: Any) -> Any:
    """Canonicalize a single ragged producer row for storage."""
    if isinstance(x, _ERROR_TYPES):
        return x
    if isinstance(x, np.ndarray) and x.ndim >= 1:
        return _unwrap_masked(x)
    if isinstance(x, list | tuple):
        row = np.empty(len(x), dtype=object)
        for k, v in enumerate(x):
            row[k] = v
        return row
    msg = (
        f"A ragged output must be a list, tuple, or ndarray per parent, "
        f"got {type(x).__name__} (convert iterables with list(...))."
    )
    raise TypeError(msg)


class RaggedArray:
    """Flat CSR-backed container for variable-length (ragged) arrays."""

    __slots__ = ("_layout", "values")

    def __init__(self, values: Any, *, lengths: npt.ArrayLike) -> None:
        lengths_arr = np.asarray(lengths)
        if lengths_arr.ndim < 1:
            msg = "`lengths` must be at least 1-dimensional."
            raise ValueError(msg)
        layout = RaggedLayout.from_lengths(lengths_arr.shape, lengths_arr)
        if isinstance(values, np.ndarray):
            arr = _unwrap_masked(values)
        else:
            _check_masked_items(values)
            try:
                arr = np.asarray(values)
            except ValueError:
                arr = as_row(values)
        if arr.ndim < 1 or arr.shape[0] != layout.total:
            msg = f"`values` must be >= 1-D with first axis {layout.total}, got {arr.shape}."
            raise ValueError(msg)
        self.values: np.ndarray = arr
        self._layout: RaggedLayout = layout

    @classmethod
    def _from_layout(cls, values: np.ndarray, layout: RaggedLayout) -> RaggedArray:
        obj = cls.__new__(cls)
        obj.values = values
        obj._layout = layout
        return obj

    @classmethod
    def from_nested(cls, data: Any, *, parent_ndim: int = 1) -> RaggedArray:
        """Construct a ``RaggedArray`` from nested lists/tuples/ndarrays."""
        if parent_ndim < 1:
            msg = f"`parent_ndim` must be >= 1, got {parent_ndim}."
            raise ValueError(msg)
        if isinstance(data, cls):
            if len(data.parent_shape) != parent_ndim:
                msg = f"Expected `parent_ndim={parent_ndim}`, got {len(data.parent_shape)}."
                raise ValueError(msg)
            return data
        parent_shape, rows = _extract_nested_rows(data, parent_ndim)
        return cls._from_flat_rows(parent_shape, rows)

    @classmethod
    def _from_rows(cls, rows: np.ndarray) -> RaggedArray:
        data = np.ma.getdata(rows)
        return cls._from_flat_rows(data.shape, list(data.ravel()))

    @classmethod
    def _from_flat_rows(cls, parent_shape: tuple[int, ...], flat: list[Any]) -> RaggedArray:
        lengths = [1 if isinstance(r, _ERROR_TYPES) else len(r) for r in flat]
        layout = RaggedLayout.from_lengths(parent_shape, lengths)
        if flat and all(isinstance(r, np.ndarray) and r.dtype != object for r in flat):
            ref = [r for r in flat if r.shape[0] > 0] or flat
            if len({(r.dtype, r.shape[1:]) for r in ref}) == 1:
                return cls._from_layout(np.concatenate(ref, axis=0), layout)
        values = np.empty(layout.total, dtype=object)
        pos = 0
        for r in flat:
            for v in (r,) if isinstance(r, _ERROR_TYPES) else r:
                values[pos] = v
                pos += 1
        return cls._from_layout(values, layout)

    @property
    def offsets(self) -> npt.NDArray[np.int64]:
        return self._layout.offsets

    @property
    def lengths(self) -> npt.NDArray[np.int64]:
        return self._layout.lengths

    @property
    def parent_shape(self) -> tuple[int, ...]:
        return self._layout.parent_shape

    @property
    def shape(self) -> tuple[int | None, ...]:
        return (*self._layout.parent_shape, None, *self.values.shape[1:])

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def dtype(self) -> np.dtype[Any]:
        return self.values.dtype

    @property
    def size(self) -> int:
        return int(self.values.size)

    def __len__(self) -> int:
        return self._layout.parent_shape[0]

    def __getitem__(
        self,
        key: int | np.integer[Any] | tuple[int | np.integer[Any], ...],
    ) -> np.ndarray:
        keys = key if isinstance(key, tuple) else (key,)
        if len(keys) != len(self.parent_shape) or not all(
            isinstance(k, int | np.integer) and not isinstance(k, bool) for k in keys
        ):
            msg = f"Expected {len(self.parent_shape)} integer index/indices, got {key!r}."
            raise TypeError(msg)
        norm = [int(k) + d if int(k) < 0 else int(k) for k, d in zip(keys, self.parent_shape)]
        if any(not 0 <= idx < d for idx, d in zip(norm, self.parent_shape)):
            msg = f"Index {key!r} out of bounds for `parent_shape={self.parent_shape}`."
            raise IndexError(msg)
        p = int(np.ravel_multi_index(tuple(norm), self.parent_shape))
        o = self._layout.offsets
        return self.values[o[p] : o[p + 1]]

    def iter_rows(self) -> Iterator[np.ndarray]:
        """Yield all parent rows in flat C-order."""
        o = self._layout.offsets
        for p in range(len(o) - 1):
            yield self.values[o[p] : o[p + 1]]

    def __iter__(self) -> Iterator[np.ndarray]:
        if len(self.parent_shape) > 1:
            msg = (
                "Iterating directly over a multi-parent RaggedArray is not supported; "
                "use `.iter_rows()` for flat C-order rows."
            )
            raise NotImplementedError(msg)
        return self.iter_rows()

    def to_list(self) -> list[Any]:
        """Convert to nested Python lists following ``parent_shape``."""
        return _nest_rows([row.tolist() for row in self.iter_rows()], self.parent_shape)

    def astype(self, dtype: Any, *, copy: bool = True) -> RaggedArray:
        """Return a new ``RaggedArray`` with ``values`` cast to ``dtype``."""
        return RaggedArray._from_layout(self.values.astype(dtype, copy=copy), self._layout)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RaggedArray):
            return NotImplemented
        return self._layout == other._layout and _values_equal(self.values, other.values)

    def _pipefunc_is_equal(
        self,
        other: RaggedArray,
        elem_is_equal: Callable[..., bool | None],
        on_error: Literal["return_none", "raise"],
    ) -> bool | None:
        if self._layout != other._layout:
            return False
        return _strict_values_equal(self.values, other.values, elem_is_equal, on_error)

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, tuple[np.ndarray, RaggedLayout]]:
        # Pickles reference `_from_layout` & `RaggedLayout` by qualname; keep aliases if renamed.
        return (RaggedArray._from_layout, (self.values, self._layout))

    def __repr__(self) -> str:
        return (
            f"RaggedArray(shape={self.shape}, lengths={self.lengths.tolist()}, dtype={self.dtype})"
        )


def _nest_rows(rows: list[Any], shape: tuple[int, ...]) -> list[Any]:
    if len(shape) == 1:
        return rows
    step = math.prod(shape[1:])
    return [_nest_rows(rows[i * step : (i + 1) * step], shape[1:]) for i in range(shape[0])]


def _extract_nested_rows(data: Any, parent_ndim: int) -> tuple[tuple[int, ...], list[Any]]:
    if not isinstance(data, list | tuple | np.ndarray) or (
        isinstance(data, np.ndarray) and data.ndim == 0
    ):
        msg = f"Expected nested list, tuple, or ndarray for ragged data, got {type(data).__name__}."
        raise TypeError(msg)
    if parent_ndim == 1:
        rows = [as_row(row) for row in data]
        return (len(rows),), rows
    if len(data) == 0:
        if isinstance(data, np.ndarray) and data.ndim >= parent_ndim:
            return tuple(int(d) for d in data.shape[:parent_ndim]), []
        return (0,) * parent_ndim, []
    sub_shape: tuple[int, ...] | None = None
    all_rows: list[Any] = []
    for item in data:
        child_shape, child_rows = _extract_nested_rows(item, parent_ndim - 1)
        if sub_shape is None:
            sub_shape = child_shape
        elif child_shape != sub_shape:
            msg = f"Inconsistent parent dimensions in ragged input: {sub_shape} vs {child_shape}."
            raise ValueError(msg)
        all_rows.extend(child_rows)
    assert sub_shape is not None
    return (len(data), *sub_shape), all_rows


def _values_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    if object not in (a.dtype, b.dtype):
        ak, bk = a.dtype.kind, b.dtype.kind
        nan_ok = ak in "fcMm" and (bk in "fc" if ak in "fc" else bk == ak)
        try:
            return bool(np.array_equal(a, b, equal_nan=nan_ok))
        except TypeError:
            return False
    return all(_elem_equal(x, y) for x, y in zip(a.flat, b.flat))


def _elem_equal(x: Any, y: Any) -> bool:
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and _values_equal(x, y)
    if type(x) is dict and type(y) is dict:
        return x.keys() == y.keys() and all(_elem_equal(x[k], y[k]) for k in x)
    if type(x) is type(y) and isinstance(x, list | tuple):
        return len(x) == len(y) and all(_elem_equal(a, b) for a, b in zip(x, y))
    try:
        neq = bool(x != y)
    except TypeError:
        return False
    return not neq or (
        isinstance(x, float | np.floating)
        and isinstance(y, float | np.floating)
        and math.isnan(x)
        and math.isnan(y)
    )


def _strict_values_equal(
    a: np.ndarray,
    b: np.ndarray,
    elem_is_equal: Callable[..., bool | None],
    on_error: Literal["return_none", "raise"],
) -> bool | None:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype != object:
        return _values_equal(a, b)
    had_none = False
    for x, y in zip(a.flat, b.flat):
        if type(x) is not type(y):
            return False
        if isinstance(x, np.ndarray):
            eq = _strict_values_equal(x, y, elem_is_equal, on_error)
        elif isinstance(x, float | np.floating):
            eq = bool(x == y or (math.isnan(x) and math.isnan(y)))
        elif isinstance(x, np.void) and x.dtype != y.dtype:
            return False
        else:
            eq = elem_is_equal(x, y, on_error=on_error)
        if eq is False:
            return False
        if eq is None:
            had_none = True
    return None if had_none else True


class RaggedInfo(NamedTuple):
    source: str
    n_parents: int
    rows: bool


def ragged_info(mapspecs: Sequence[MapSpec]) -> dict[str, RaggedInfo]:
    """Map every ragged array name to its layout source, parent count, and storage mode."""
    info: dict[str, RaggedInfo] = {}
    for spec in mapspecs:
        group = spec.ragged_group
        if group is None:
            continue
        n = len(group) - 1
        ins = [x.name for x in spec.inputs if x.ragged_axis is not None]
        for name in ins:
            info.setdefault(name, RaggedInfo(name, n, rows=False))
        outs = [x.name for x in spec.outputs if x.ragged_axis is not None]
        source = info[ins[0]].source if ins else outs[0]
        for name in outs:
            info[name] = RaggedInfo(source, n, rows=not ins)
    return info


def view_shapes(
    spec: MapSpec,
    shapes: dict[OUTPUT_TYPE, ShapeTuple],
    info: dict[str, RaggedInfo],
    layouts: dict[str, RaggedLayout],
) -> dict[str, ShapeTuple]:
    """Return input shapes for ragged and parent-joined inputs in ``spec.lowered`` coordinates."""

    def _dims(name: str) -> tuple[ShapeTuple, int | Literal["?"]]:
        source = info[name].source
        layout = layouts.get(source)
        return (layout.parent_shape, layout.total) if layout is not None else (shapes[source], "?")

    out: dict[str, ShapeTuple] = {}
    group = None if spec.is_ragged_producer else spec.ragged_group
    parents = set(group[:-1]) if group is not None else set()
    parent_dims, total = (
        _dims(next(x.name for x in spec.inputs if x.ragged_axis is not None))
        if group is not None
        else ((), "?")
    )
    for x in spec.inputs:
        if (rinfo := info.get(x.name)) is not None:
            p_shape, tot = _dims(x.name)
            trailing = () if rinfo.rows else tuple(shapes[x.name][1:])
            flat_form = x.ragged_axis is not None
            out[x.name] = (tot, *trailing) if flat_form else (*p_shape, tot, *trailing)
        elif group is not None and parents & set(x.axes):
            validate_parent_dims(x, shapes[x.name], group, parent_dims)
            rest = tuple(d for a, d in zip(x.axes, shapes[x.name]) if a not in parents)
            out[x.name] = (total, *rest)
    return out


def validate_parent_dims(
    spec: ArraySpec,
    shape: ShapeTuple,
    group: tuple[str, ...],
    parent_dims: ShapeTuple,
) -> None:
    """Validate that a parent-joined input's shape matches the ragged parent dimensions."""
    spec.validate(shape)
    parents = group[:-1]
    for axis, dim in zip(spec.axes, shape):
        if axis in parents:
            expected = parent_dims[parents.index(axis)]
            if dim != "?" and expected not in ("?", dim):
                msg = f"Dimension mismatch for `{spec.name}` along `{axis}`: expected {expected}, got {dim}."
                raise ValueError(msg)


def layout_changed_error(source: str) -> ValueError:
    """Return the standard error when a ragged layout changes during resume."""
    msg = (
        f"The ragged layout of `{source}` changed since the previous run; "
        "use a new `run_folder` or `resume=False`."
    )
    return ValueError(msg)


def require_ragged_root(name: str, inputs: dict[str, Any]) -> None:
    """Raise ``NotImplementedError`` if a ragged root input is omitted from ``inputs``."""
    if name not in inputs:
        msg = (
            f"Ragged root input `{name}` must be provided in `inputs` "
            "(defaults and bound values are not supported)."
        )
        raise NotImplementedError(msg)
