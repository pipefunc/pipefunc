"""Ragged array data model and layout utilities."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np

from pipefunc.exceptions import ErrorSnapshot, PropagatedErrorSnapshot

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from pipefunc._pipeline._types import OUTPUT_TYPE

    from ._mapspec import MapSpec
    from ._types import ShapeTuple

_ERR = (ErrorSnapshot, PropagatedErrorSnapshot)


class RaggedLayout:
    """CSR-style layout describing row lengths across a parent grid."""

    __slots__ = ("offsets", "parent_shape")

    def __init__(self, parent_shape: tuple[int, ...], offsets: np.ndarray) -> None:
        self.parent_shape = tuple(int(d) for d in parent_shape)
        arr = np.array(offsets, dtype=np.int64, copy=True)
        arr.flags.writeable = False
        self.offsets = arr

    @classmethod
    def from_lengths(cls, parent_shape: tuple[int, ...], lengths: Any) -> RaggedLayout:
        """Build a layout from a parent shape and per-parent row lengths."""
        offsets = np.zeros(int(np.prod(parent_shape)) + 1, dtype=np.int64)
        np.cumsum(np.asarray(lengths, dtype=np.int64).ravel(), out=offsets[1:])
        return cls(parent_shape, offsets)

    @property
    def total(self) -> int:
        """Return total number of flat elements across all parent rows."""
        return int(self.offsets[-1])

    @property
    def lengths(self) -> np.ndarray:
        """Return per-parent row lengths reshaped to ``parent_shape``."""
        return np.diff(self.offsets).reshape(self.parent_shape)

    def locate(self, j: int) -> tuple[int, int]:
        """Map a flat element index ``j`` to ``(flat_parent_index, local_offset)``."""
        p = int(np.searchsorted(self.offsets, j, side="right")) - 1
        return p, j - int(self.offsets[p])

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, RaggedLayout)
            and self.parent_shape == other.parent_shape
            and bool(np.array_equal(self.offsets, other.offsets))
        )

    __hash__ = None  # type: ignore[assignment]

    def __deepcopy__(self, memo: dict[int, Any]) -> RaggedLayout:
        return self

    def __repr__(self) -> str:
        return f"RaggedLayout(parent_shape={self.parent_shape}, total={self.total})"

    def save(self, path: Path) -> None:
        """Persist layout to an ``.npz`` file atomically."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        np.savez(
            tmp,
            parent_shape=np.asarray(self.parent_shape, dtype=np.int64),
            offsets=self.offsets,
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> RaggedLayout:
        """Load layout from an ``.npz`` file."""
        with np.load(path) as data:
            parent_shape = tuple(int(x) for x in data["parent_shape"])
            offsets = data["offsets"]
        return cls(parent_shape, offsets)


def as_row(x: Any) -> Any:
    """Canonicalize a single ragged producer row to an ndarray (or keep an error snapshot)."""
    if isinstance(x, _ERR) or (isinstance(x, np.ndarray) and x.ndim >= 1):
        return x
    if isinstance(x, (list, tuple)):
        row = np.empty(len(x), dtype=object)
        for k, v in enumerate(x):
            row[k] = v
        return row
    msg = f"A ragged output must be a list, tuple, or ndarray per parent, got {type(x).__name__}."
    raise TypeError(msg)


def _collect_nested_rows(data: Any, depth: int) -> tuple[list[Any], tuple[int, ...]]:
    """Flatten nested parent axes of ``data`` down to ``depth`` levels of rows."""
    if isinstance(data, np.ndarray):
        if data.ndim == 0:
            msg = f"Expected a nested sequence of depth {depth} for ragged input, got 0-D ndarray."
            raise TypeError(msg)
        if data.ndim >= depth:
            parent_shape = data.shape[:depth]
            return [data[idx] for idx in np.ndindex(parent_shape)], parent_shape
    elif not isinstance(data, (list, tuple)):
        msg = (
            f"Expected a nested sequence of depth {depth} for ragged input, "
            f"got {type(data).__name__}."
        )
        raise TypeError(msg)
    if depth == 1:
        return list(data), (len(data),)
    if len(data) == 0:
        return [], (0,) * depth
    child_results = [_collect_nested_rows(item, depth - 1) for item in data]
    sub_shape = child_results[0][1]
    if any(shape != sub_shape for _, shape in child_results[1:]):
        msg = "Parent axes of a nested ragged input must be rectangular."
        raise ValueError(msg)
    rows = [row for sub_rows, _ in child_results for row in sub_rows]
    return rows, (len(data), *sub_shape)


def _elem_equal(x: Any, y: Any) -> bool:
    if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
        return bool(np.array_equal(x, y))
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return False
    return bool(x == y)


class RaggedArray:
    """Variable-length array stored as flat ``values`` plus CSR ``layout``."""

    def __init__(self, values: Any, lengths: Any) -> None:
        lengths_arr = np.asarray(lengths, dtype=np.int64)
        if lengths_arr.ndim < 1 or bool(np.any(lengths_arr < 0)):
            msg = "lengths must be an array of non-negative integers with ndim >= 1."
            raise ValueError(msg)
        layout = RaggedLayout.from_lengths(lengths_arr.shape, lengths_arr)
        values_arr = values if isinstance(values, np.ndarray) else np.asarray(values)
        if values_arr.ndim < 1 or values_arr.shape[0] != layout.total:
            first_dim = values_arr.shape[0] if values_arr.ndim >= 1 else "scalar"
            msg = f"values first dimension ({first_dim}) must equal total length ({layout.total})."
            raise ValueError(msg)
        self.values: np.ndarray = values_arr
        self.layout: RaggedLayout = layout

    @classmethod
    def _from_layout(cls, values: Any, layout: RaggedLayout) -> RaggedArray:
        obj = cls.__new__(cls)
        obj.values = values
        obj.layout = layout
        return obj

    @classmethod
    def from_nested(cls, data: Any, parent_ndim: int = 1) -> RaggedArray:
        """Construct a ``RaggedArray`` from nested sequences, an object ndarray, or a ``RaggedArray``."""
        if parent_ndim < 1:
            msg = f"parent_ndim must be >= 1, got {parent_ndim}."
            raise ValueError(msg)
        if isinstance(data, cls):
            if len(data.layout.parent_shape) != parent_ndim:
                msg = (
                    f"Expected RaggedArray with {parent_ndim} parent axis(es), "
                    f"got {len(data.layout.parent_shape)}."
                )
                raise ValueError(msg)
            return data
        if isinstance(data, np.ndarray) and data.ndim >= parent_ndim:
            parent_shape = data.shape[:parent_ndim]
            cells = np.empty(parent_shape, dtype=object)
            for idx in np.ndindex(parent_shape):
                cells[idx] = as_row(data[idx])
            return cls.from_rows(cells, parent_shape=parent_shape)
        rows_list, parent_shape = _collect_nested_rows(data, parent_ndim)
        cells = np.empty(len(rows_list), dtype=object)
        for k, row in enumerate(rows_list):
            cells[k] = as_row(row)
        return cls.from_rows(cells.reshape(parent_shape), parent_shape=parent_shape)

    @classmethod
    def from_rows(cls, rows: Any, parent_shape: tuple[int, ...] | None = None) -> RaggedArray:
        """Construct a ``RaggedArray`` from a parent-shaped grid of row arrays."""
        if isinstance(rows, cls):
            return rows
        if not isinstance(rows, np.ndarray):
            cells = np.empty(len(rows), dtype=object)
            for k, r in enumerate(rows):
                cells[k] = as_row(r)
            rows = cells
        mask = np.ma.getmaskarray(rows).ravel()
        flat = [
            np.empty(0, dtype=object) if m else r for r, m in zip(np.ma.getdata(rows).ravel(), mask)
        ]
        lengths = [1 if isinstance(r, _ERR) else len(r) for r in flat]
        resolved_parent_shape = rows.shape if parent_shape is None else parent_shape
        layout = RaggedLayout.from_lengths(resolved_parent_shape, lengths)
        numeric = [r for r in flat if isinstance(r, np.ndarray) and r.dtype != object]
        if len(numeric) == len(flat) and flat and len({r.shape[1:] for r in flat}) == 1:
            return cls._from_layout(np.concatenate(flat), layout)
        values = np.empty(layout.total, dtype=object)
        k = 0
        for r in flat:
            for v in [r] if isinstance(r, _ERR) else r:
                values[k] = v
                k += 1
        return cls._from_layout(values, layout)

    @property
    def lengths(self) -> np.ndarray:
        """Return per-parent row lengths reshaped to ``parent_shape``."""
        return self.layout.lengths

    @property
    def offsets(self) -> np.ndarray:
        """Return read-only CSR offsets."""
        return self.layout.offsets

    @property
    def parent_shape(self) -> tuple[int, ...]:
        """Return parent grid shape."""
        return self.layout.parent_shape

    def __len__(self) -> int:
        return self.layout.parent_shape[0]

    def __getitem__(self, key: int | np.integer | tuple[int | np.integer, ...]) -> Any:
        parent_shape = self.layout.parent_shape
        idx = key if isinstance(key, tuple) else (key,)
        if len(idx) != len(parent_shape) or not all(
            isinstance(k, (int, np.integer)) and not isinstance(k, bool) for k in idx
        ):
            msg = f"RaggedArray indexing requires {len(parent_shape)} integer parent index(es)."
            raise TypeError(msg)
        norm: list[int] = []
        for k, size in zip(idx, parent_shape):
            ki = int(k)
            if ki < 0:
                ki += size
            if not 0 <= ki < size:
                msg = f"Index {k} out of bounds for axis with size {size}."
                raise IndexError(msg)
            norm.append(ki)
        p = int(np.ravel_multi_index(tuple(norm), parent_shape))
        o = self.layout.offsets
        return self.values[o[p] : o[p + 1]]

    def __iter__(self) -> Iterator[Any]:
        o = self.layout.offsets
        for p in range(len(o) - 1):
            yield self.values[o[p] : o[p + 1]]

    def to_list(self) -> list[Any]:
        """Convert to nested Python lists following ``parent_shape``."""
        o = self.layout.offsets
        flat = [list(self.values[o[p] : o[p + 1]]) for p in range(len(o) - 1)]

        def _nest(items: list[Any], shape: tuple[int, ...]) -> list[Any]:
            if len(shape) == 1:
                return items
            step = int(np.prod(shape[1:]))
            return [_nest(items[i * step : (i + 1) * step], shape[1:]) for i in range(shape[0])]

        return _nest(flat, self.layout.parent_shape)

    def astype(self, dtype: Any) -> RaggedArray:
        """Return a new ``RaggedArray`` with ``values`` cast to ``dtype``."""
        return RaggedArray._from_layout(np.asarray(self.values).astype(dtype), self.layout)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RaggedArray) or self.layout != other.layout:
            return False
        a = np.asarray(self.values)
        b = np.asarray(other.values)
        if a.shape != b.shape:
            return False
        if object not in (a.dtype, b.dtype):
            return bool(np.array_equal(a, b))
        return all(_elem_equal(x, y) for x, y in zip(a.flat, b.flat))

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return (
            f"RaggedArray(parent_shape={self.parent_shape}, "
            f"total={self.layout.total}, dtype={np.asarray(self.values).dtype})"
        )


class RaggedInfo(NamedTuple):
    """Metadata describing how a ragged array is stored and which layout it shares."""

    source: str
    n_parents: int
    rows: bool


def ragged_info(mapspecs: Sequence[MapSpec]) -> dict[str, RaggedInfo]:
    """Compute ragged metadata for all ragged arrays in topologically ordered ``mapspecs``."""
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
    """Return shapes of ragged and parent-joined inputs in ``spec.lowered`` coordinates."""

    def dims(name: str) -> tuple[ShapeTuple, int | Literal["?"]]:
        source = info[name].source
        layout = layouts.get(source)
        if layout is not None:
            return layout.parent_shape, layout.total
        return tuple(shapes[source]), "?"

    out: dict[str, ShapeTuple] = {}
    group = spec.ragged_group
    consumer = group is not None and not spec.is_ragged_producer
    parents = set(group[:-1]) if consumer and group is not None else set()
    total: int | Literal["?"] = "?"
    if consumer:
        total = dims(next(x.name for x in spec.inputs if x.ragged_axis is not None))[1]
    for x in spec.inputs:
        if x.name in info:
            parent_shape, tot = dims(x.name)
            trailing = () if info[x.name].rows else tuple(shapes[x.name][1:])
            flat_form = consumer and x.ragged_axis is not None
            out[x.name] = (tot, *trailing) if flat_form else (*parent_shape, tot, *trailing)
        elif parents & set(x.axes):
            rest = tuple(d for a, d in zip(x.axes, shapes[x.name]) if a not in parents)
            out[x.name] = (total, *rest)
    return out
