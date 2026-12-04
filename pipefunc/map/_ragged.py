"""Core CSR ragged array representation, layout metadata, and staging helpers."""

from __future__ import annotations

import functools
import importlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from pipefunc._utils import dump, load, prod, requires
from pipefunc.exceptions import ErrorSnapshot, PropagatedErrorSnapshot

if TYPE_CHECKING:
    from pathlib import Path

    from ._storage_array._base import StorageBase

_DISALLOWED_ROW_TYPES = (str, bytes, bytearray, memoryview, Mapping)


def validate_ragged_row(
    value: Any,
    output_name: str,
    func_name: str | None = None,
) -> list[Any]:
    """Validate and convert a single ragged row returned by a producer or root input."""
    src = (
        f"Ragged producer '{func_name}' output '{output_name}'"
        if func_name
        else f"Ragged input '{output_name}'"
    )
    if isinstance(value, _DISALLOWED_ROW_TYPES):
        msg = (
            f"{src} must return a sequence of elements, not `{type(value).__name__}`."
            " Wrap strings, bytes, or dicts in a list or tuple if they are individual elements."
        )
        raise TypeError(msg)
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            msg = f"{src} must return a 1-D or higher sequence, not a 0-D numpy scalar."
            raise TypeError(msg)
        return [value[i] for i in range(value.shape[0])]
    if isinstance(value, Iterable):
        return list(value)
    msg = (
        f"{src} must return a sequence of elements, not non-iterable `{type(value).__name__}`."
        " Wrap scalar values in a list or tuple."
    )
    raise TypeError(msg)


@dataclass(frozen=True)
class RaggedLayout:
    """CSR offset layout metadata for a ragged array."""

    parent_axes: tuple[str, ...]
    parent_shape: tuple[int, ...]
    ragged_axis: str
    offsets: npt.NDArray[np.int64]
    error_parents: tuple[int, ...] = ()

    __hash__ = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not self.parent_axes:
            msg = "RaggedLayout requires at least one parent axis."
            raise ValueError(msg)
        if len(self.parent_axes) != len(self.parent_shape):
            msg = (
                f"`parent_axes` length ({len(self.parent_axes)}) must match"
                f" `parent_shape` length ({len(self.parent_shape)})."
            )
            raise ValueError(msg)
        if any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in self.parent_shape):
            msg = f"`parent_shape` must contain non-negative integers, got {self.parent_shape}."
            raise ValueError(msg)

        offsets = np.asarray(self.offsets, dtype=np.int64)
        expected_len = prod(self.parent_shape) + 1
        if offsets.ndim != 1 or len(offsets) != expected_len:
            msg = f"`offsets` must be 1-D with length {expected_len}, got shape {offsets.shape}."
            raise ValueError(msg)
        if offsets[0] != 0:
            msg = f"`offsets[0]` must be 0, got {offsets[0]}."
            raise ValueError(msg)
        if np.any(offsets[1:] < offsets[:-1]):
            msg = "`offsets` must be monotonically non-decreasing."
            raise ValueError(msg)
        object.__setattr__(self, "offsets", offsets)

        n_parents = prod(self.parent_shape)
        errors = tuple(sorted({int(p) for p in self.error_parents}))
        for p in errors:
            if not (0 <= p < n_parents):
                msg = f"Error parent index {p} out of bounds for {n_parents} parents."
                raise ValueError(msg)
            if int(offsets[p + 1] - offsets[p]) != 1:
                msg = f"Error parent index {p} must occupy exactly 1 flat slot."
                raise ValueError(msg)
        object.__setattr__(self, "error_parents", errors)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RaggedLayout):
            return NotImplemented
        return (
            self.parent_axes == other.parent_axes
            and self.parent_shape == other.parent_shape
            and self.ragged_axis == other.ragged_axis
            and self.error_parents == other.error_parents
            and bool(np.array_equal(self.offsets, other.offsets))
        )

    @property
    def n_parents(self) -> int:
        """Total number of parent entries (``prod(parent_shape)``)."""
        return prod(self.parent_shape)

    @property
    def total(self) -> int:
        """Total number of flat CSR elements (``offsets[-1]``)."""
        return int(self.offsets[-1])

    @property
    def flat_lengths(self) -> npt.NDArray[np.int64]:
        """1-D array of row lengths for each flat parent index."""
        return np.diff(self.offsets)

    @property
    def lengths(self) -> npt.NDArray[np.int64]:
        """Per-parent row lengths reshaped to ``parent_shape``."""
        return self.flat_lengths.reshape(self.parent_shape)

    @functools.cached_property
    def error_parent_set(self) -> frozenset[int]:
        """Set of flat parent indices carrying an error snapshot."""
        return frozenset(self.error_parents)

    @property
    def has_errors(self) -> bool:
        """Whether any parent failed and occupies a 1-slot error entry."""
        return bool(self.error_parents)

    @functools.cached_property
    def parent_indices(self) -> npt.NDArray[np.int64]:
        """1-D int64 array mapping each flat CSR slot to its flat parent index."""
        return np.repeat(np.arange(self.n_parents, dtype=np.int64), self.flat_lengths)

    def row_slice(self, parent_flat_idx: int) -> slice:
        """Return ``slice(start, stop)`` into flat storage for ``parent_flat_idx``."""
        return slice(int(self.offsets[parent_flat_idx]), int(self.offsets[parent_flat_idx + 1]))

    def parent_index_for_flat(self, flat_idx: int) -> tuple[int, ...]:
        """Return multi-dimensional parent coordinates for ``flat_idx``."""
        parent_flat = int(self.parent_indices[flat_idx])
        return tuple(int(c) for c in np.unravel_index(parent_flat, self.parent_shape))

    def flat_indices_for_parent_mask(
        self,
        parent_mask: npt.NDArray[np.bool_],
    ) -> npt.NDArray[np.int64]:
        """Return flat CSR indices belonging to parents where ``parent_mask`` is True."""
        if self.total == 0:
            return np.empty(0, dtype=np.int64)
        flat_mask = np.asarray(parent_mask, dtype=bool).ravel()
        return np.flatnonzero(flat_mask[self.parent_indices]).astype(np.int64)

    @classmethod
    def from_lengths(
        cls,
        parent_axes: tuple[str, ...],
        parent_shape: tuple[int, ...],
        ragged_axis: str,
        lengths: Sequence[int] | npt.NDArray[np.integer[Any]],
        *,
        error_parents: Sequence[int] = (),
    ) -> RaggedLayout:
        """Construct a ``RaggedLayout`` from flat per-parent lengths."""
        lengths_arr = np.asarray(lengths, dtype=np.int64).ravel()
        offsets = np.empty(len(lengths_arr) + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(lengths_arr, out=offsets[1:])
        return cls(parent_axes, parent_shape, ragged_axis, offsets, tuple(error_parents))

    def rebind_axes(self, parent_axes: tuple[str, ...], ragged_axis: str) -> RaggedLayout:
        """Return a copy of this layout with updated axis names."""
        if len(parent_axes) != len(self.parent_shape):
            msg = (
                f"Expected {len(parent_axes)} parent axes for `{parent_axes}`,"
                f" got RaggedLayout with parent_shape {self.parent_shape}."
            )
            raise ValueError(msg)
        return RaggedLayout(
            parent_axes,
            self.parent_shape,
            ragged_axis,
            self.offsets,
            self.error_parents,
        )

    def slice_parents(
        self,
        key: tuple[int | slice, ...],
    ) -> tuple[RaggedLayout, npt.NDArray[np.int64]]:
        """Slice parent axes and return ``(new_layout, flat_index_selector)``."""
        parent_grid = np.arange(self.n_parents, dtype=np.int64).reshape(self.parent_shape)
        selected = parent_grid[key]
        new_parent_shape = tuple(int(s) for s in selected.shape)
        new_parent_axes = tuple(ax for ax, k in zip(self.parent_axes, key) if isinstance(k, slice))
        flat_selected = [int(p) for p in selected.ravel()]
        new_lengths = [int(self.offsets[p + 1] - self.offsets[p]) for p in flat_selected]
        new_errors = [
            new_p for new_p, old_p in enumerate(flat_selected) if old_p in self.error_parent_set
        ]
        ranges = [
            np.arange(int(self.offsets[p]), int(self.offsets[p + 1]), dtype=np.int64)
            for p in flat_selected
            if self.offsets[p + 1] > self.offsets[p]
        ]
        flat_selector = np.concatenate(ranges) if ranges else np.empty(0, dtype=np.int64)
        new_layout = RaggedLayout.from_lengths(
            new_parent_axes,
            new_parent_shape,
            self.ragged_axis,
            new_lengths,
            error_parents=new_errors,
        )
        return new_layout, flat_selector

    def to_metadata(self) -> dict[str, Any]:
        """Serialize JSON-compatible layout metadata (without ``offsets``)."""
        return {
            "parent_axes": list(self.parent_axes),
            "parent_shape": list(self.parent_shape),
            "ragged_axis": self.ragged_axis,
            "error_parents": list(self.error_parents),
        }

    @classmethod
    def from_metadata(cls, meta: dict[str, Any], offsets: npt.NDArray[np.int64]) -> RaggedLayout:
        """Reconstruct a ``RaggedLayout`` from JSON metadata and ``offsets``."""
        return cls(
            parent_axes=tuple(meta["parent_axes"]),
            parent_shape=tuple(meta["parent_shape"]),
            ragged_axis=meta["ragged_axis"],
            offsets=offsets,
            error_parents=tuple(meta.get("error_parents", ())),
        )


def save_ragged_offsets(layouts: dict[str, RaggedLayout], path: Path) -> None:
    """Persist all ``RaggedLayout.offsets`` arrays into a single ``.npz`` file."""
    arrays: dict[str, Any] = {name: layout.offsets for name, layout in layouts.items()}
    np.savez(path, **arrays)


def load_ragged_offsets(path: Path) -> dict[str, npt.NDArray[np.int64]]:
    """Load ``RaggedLayout.offsets`` arrays from a ``.npz`` file."""
    with np.load(path) as data:
        return {name: np.asarray(data[name], dtype=np.int64) for name in data.files}


def _normalize_index(idx: int, size: int, axis_name: str) -> int:
    norm = idx if idx >= 0 else idx + size
    if not (0 <= norm < size):
        msg = f"Index {idx} is out of bounds for axis '{axis_name}' with size {size}."
        raise IndexError(msg)
    return norm


def _arrays_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    if isinstance(a, np.ma.MaskedArray) or isinstance(b, np.ma.MaskedArray):
        a_mask, b_mask = np.ma.getmaskarray(a), np.ma.getmaskarray(b)
        if not np.array_equal(a_mask, b_mask):
            return False
        a_data, b_data = np.ma.getdata(a), np.ma.getdata(b)
        if object not in (a_data.dtype, b_data.dtype):
            return bool(np.array_equal(a_data[~a_mask], b_data[~b_mask], equal_nan=True))
        return all(
            m or _values_equal(va, vb) for va, vb, m in zip(a_data.flat, b_data.flat, a_mask.flat)
        )
    if object not in (a.dtype, b.dtype):
        return bool(np.array_equal(a, b, equal_nan=True))
    return all(_values_equal(va, vb) for va, vb in zip(a.flat, b.flat))


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return _arrays_equal(a, b)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return False
    return bool(a == b)


class RaggedArray:
    """Container for a ragged array backed by flat CSR NumPy storage and a ``RaggedLayout``."""

    __hash__ = None  # type: ignore[assignment]

    def __init__(
        self,
        flat_data: np.ndarray,
        layout: RaggedLayout,
        *,
        logical_axes: tuple[str, ...] | None = None,
        extra_axes: tuple[str, ...] | None = None,
    ) -> None:
        if not isinstance(flat_data, np.ndarray):
            flat_data = np.asarray(flat_data, dtype=object)
        if flat_data.ndim < 1:
            msg = f"`flat_data` must be at least 1-D, got shape {flat_data.shape}."
            raise ValueError(msg)
        if flat_data.shape[0] != layout.total:
            msg = f"`flat_data.shape[0]` ({flat_data.shape[0]}) != `layout.total` ({layout.total})."
            raise ValueError(msg)

        extra_ndim = flat_data.ndim - 1
        if extra_axes is None:
            extra_axes = tuple(f"dim_{i}" for i in range(extra_ndim))
        elif len(extra_axes) != extra_ndim:
            msg = f"`extra_axes` length ({len(extra_axes)}) != `flat_data.ndim - 1` ({extra_ndim})."
            raise ValueError(msg)

        if logical_axes is None:
            logical_axes = (*layout.parent_axes, layout.ragged_axis, *extra_axes)
        else:
            expected = set(layout.parent_axes) | {layout.ragged_axis} | set(extra_axes)
            if set(logical_axes) != expected or len(logical_axes) != len(expected):
                msg = f"`logical_axes` ({logical_axes}) must permute {expected}."
                raise ValueError(msg)

        self.flat_data: np.ndarray = flat_data
        self.layout: RaggedLayout = layout
        self.logical_axes: tuple[str, ...] = logical_axes
        self.extra_axes: tuple[str, ...] = extra_axes

    @classmethod
    def from_lists(
        cls,
        rows: Sequence[Sequence[Any]],
        *,
        parent_axes: tuple[str, ...] = ("i",),
        ragged_axis: str = "j",
    ) -> RaggedArray:
        """Create a 1-D parent ``RaggedArray`` from a sequence of variable-length rows."""
        return cls.from_nested(rows, parent_axes=parent_axes, ragged_axis=ragged_axis)

    @classmethod
    def from_nested(
        cls,
        data: Any,
        *,
        parent_axes: tuple[str, ...],
        ragged_axis: str,
        name: str = "?",
        func_name: str | None = None,
    ) -> RaggedArray:
        """Create a ``RaggedArray`` from nested sequences with regular parent dimensions."""
        if not parent_axes:
            msg = "RaggedArray requires at least one parent axis."
            raise ValueError(msg)
        parent_shape, flat_rows = _extract_nested_rows(data, len(parent_axes), name, func_name)
        layout = RaggedLayout.from_lengths(
            parent_axes,
            parent_shape,
            ragged_axis,
            [len(row) for row in flat_rows],
        )
        flat_data = np.empty(layout.total, dtype=object)
        pos = 0
        for row in flat_rows:
            for item in row:
                flat_data[pos] = item
                pos += 1
        return cls(flat_data, layout, logical_axes=(*parent_axes, ragged_axis), extra_axes=())

    @classmethod
    def from_storage(
        cls,
        storage: StorageBase,
        layout: RaggedLayout,
        *,
        logical_axes: tuple[str, ...] | None = None,
        extra_axes: tuple[str, ...] | None = None,
    ) -> RaggedArray:
        """Load a ``RaggedArray`` from a flat rectangular ``StorageBase``."""
        return cls(storage.to_array(), layout, logical_axes=logical_axes, extra_axes=extra_axes)

    @property
    def parent_shape(self) -> tuple[int, ...]:
        """Shape of the regular parent dimensions."""
        return self.layout.parent_shape

    @property
    def parent_axes(self) -> tuple[str, ...]:
        """Names of the regular parent axes."""
        return self.layout.parent_axes

    @property
    def ragged_axis(self) -> str:
        """Name of the ragged axis."""
        return self.layout.ragged_axis

    @property
    def offsets(self) -> npt.NDArray[np.int64]:
        """CSR offsets array of shape ``(prod(parent_shape) + 1,)``."""
        return self.layout.offsets

    @property
    def lengths(self) -> npt.NDArray[np.int64]:
        """Per-parent row lengths reshaped to ``parent_shape``."""
        return self.layout.lengths

    @property
    def total(self) -> int:
        """Total number of flat CSR slots."""
        return self.layout.total

    @property
    def ndim(self) -> int:
        """Number of logical dimensions."""
        return len(self.logical_axes)

    @property
    def dtype(self) -> np.dtype[Any]:
        """NumPy dtype of the underlying flat storage."""
        return self.flat_data.dtype

    @property
    def error_parents(self) -> tuple[int, ...]:
        """Sorted unique flat parent indices that failed under ``error_handling='continue'``."""
        return self.layout.error_parents

    @property
    def contains_error(self) -> bool:
        """Whether this array contains any ``ErrorSnapshot`` or ``PropagatedErrorSnapshot``."""
        if self.layout.has_errors:
            return True
        if self.flat_data.dtype != object:
            return False
        data = (
            np.ma.getdata(self.flat_data)
            if isinstance(self.flat_data, np.ma.MaskedArray)
            else self.flat_data
        )
        return any(isinstance(v, (ErrorSnapshot, PropagatedErrorSnapshot)) for v in data.flat)

    @property
    def shape(self) -> tuple[int | None, ...]:
        """Logical shape tuple with ``None`` at the ragged axis position."""
        dim_sizes: dict[str, int | None] = {
            **dict(zip(self.layout.parent_axes, self.layout.parent_shape)),
            self.layout.ragged_axis: None,
            **dict(zip(self.extra_axes, (int(s) for s in self.flat_data.shape[1:]))),
        }
        return tuple(dim_sizes[ax] for ax in self.logical_axes)

    def __len__(self) -> int:
        first_dim = self.shape[0]
        if first_dim is None:
            msg = "Ragged axis at dimension 0 has no single length."
            raise TypeError(msg)
        return first_dim

    def __iter__(self) -> Iterator[Any]:
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, key: int | slice | tuple[int | slice, ...]) -> Any:
        raw_key = key if isinstance(key, tuple) else (key,)
        if len(raw_key) > self.ndim:
            msg = f"Too many indices for RaggedArray: array is {self.ndim}-D, got {len(raw_key)}."
            raise IndexError(msg)
        full_key: list[int | slice] = []
        for item in raw_key:
            if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                full_key.append(int(item))
            elif isinstance(item, slice):
                full_key.append(item)
            else:
                msg = f"Unsupported RaggedArray index type: {type(item).__name__}."
                raise TypeError(msg)
        full_key.extend([slice(None)] * (self.ndim - len(full_key)))

        axis_to_key = dict(zip(self.logical_axes, full_key))
        parent_keys = tuple(axis_to_key[ax] for ax in self.layout.parent_axes)
        ragged_key = axis_to_key[self.layout.ragged_axis]
        extra_keys = tuple(axis_to_key[ax] for ax in self.extra_axes)

        sub_flat = self.flat_data[(slice(None), *extra_keys)]
        rem_extra = tuple(ax for ax, k in zip(self.extra_axes, extra_keys) if isinstance(k, slice))
        rem_logical = tuple(
            ax for ax, k in zip(self.logical_axes, full_key) if isinstance(k, slice)
        )

        if all(isinstance(k, int) for k in parent_keys):
            return self._getitem_single_parent(
                parent_keys,  # type: ignore[arg-type]
                ragged_key,
                sub_flat,
                rem_extra,
                rem_logical,
            )
        if isinstance(ragged_key, int):
            msg = "Cannot index a ragged axis with an integer while slicing parent axes."
            raise IndexError(msg)
        new_layout, flat_sel = self.layout.slice_parents(parent_keys)
        new_flat = sub_flat[flat_sel]
        if ragged_key != slice(None):
            new_layout, new_flat = _slice_ragged_axis(new_layout, new_flat, ragged_key)
        return RaggedArray(
            new_flat,
            new_layout,
            logical_axes=rem_logical,
            extra_axes=rem_extra,
        )

    def _getitem_single_parent(
        self,
        parent_keys: tuple[int, ...],
        ragged_key: int | slice,
        sub_flat: np.ndarray,
        rem_extra: tuple[str, ...],
        rem_logical: tuple[str, ...],
    ) -> Any:
        norm_parent = tuple(
            _normalize_index(k, s, ax)
            for k, s, ax in zip(parent_keys, self.layout.parent_shape, self.layout.parent_axes)
        )
        parent_flat = int(np.ravel_multi_index(norm_parent, self.layout.parent_shape))
        start, stop = (
            int(self.layout.offsets[parent_flat]),
            int(self.layout.offsets[parent_flat + 1]),
        )
        if parent_flat in self.layout.error_parent_set:
            return sub_flat[start]
        row = sub_flat[start:stop]
        if isinstance(ragged_key, int):
            return row[_normalize_index(ragged_key, stop - start, self.layout.ragged_axis)]
        sliced = row[ragged_key]
        current_axes = (self.layout.ragged_axis, *rem_extra)
        if rem_logical != current_axes:
            sliced = np.transpose(sliced, [current_axes.index(ax) for ax in rem_logical])
        return sliced

    def to_list(self) -> list[Any]:
        """Convert to nested Python lists; error parents preserve their snapshot directly."""
        return [
            item.to_list()
            if isinstance(item, RaggedArray)
            else (item.tolist() if isinstance(item, np.ndarray) else item)
            for item in self
        ]

    def astype(self, dtype: Any, *, copy: bool = True) -> RaggedArray:
        """Return a new ``RaggedArray`` with ``flat_data`` cast to ``dtype``."""
        return RaggedArray(
            self.flat_data.astype(dtype, copy=copy),
            self.layout,
            logical_axes=self.logical_axes,
            extra_axes=self.extra_axes,
        )

    def to_awkward(self) -> Any:
        """Convert to an ``awkward.Array`` (requires optional ``awkward`` package)."""
        requires("awkward", reason="RaggedArray.to_awkward")
        ak = importlib.import_module("awkward")
        if (
            not self.layout.error_parents
            and len(self.layout.parent_shape) == 1
            and self.logical_axes[:2] == (self.layout.parent_axes[0], self.layout.ragged_axis)
        ):
            data = (
                np.ma.getdata(self.flat_data)
                if isinstance(self.flat_data, np.ma.MaskedArray)
                else self.flat_data
            )
            content = ak.from_numpy(data) if data.dtype != object else ak.Array(data.tolist())
            return ak.Array(
                ak.contents.ListOffsetArray(ak.index.Index64(self.layout.offsets), content.layout),
            )
        return ak.Array(self.to_list())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RaggedArray):
            return NotImplemented
        return (
            self.layout == other.layout
            and self.logical_axes == other.logical_axes
            and self.extra_axes == other.extra_axes
            and _arrays_equal(self.flat_data, other.flat_data)
        )

    def __repr__(self) -> str:
        return (
            f"RaggedArray(shape={self.shape}, total={self.total},"
            f" lengths={self.lengths.tolist()}, dtype={self.dtype})"
        )


def _extract_nested_rows(
    data: Any,
    n_parent_dims: int,
    name: str,
    func_name: str | None,
) -> tuple[tuple[int, ...], list[list[Any]]]:
    if isinstance(data, _DISALLOWED_ROW_TYPES) or not isinstance(data, (Sequence, np.ndarray)):
        msg = f"Expected nested sequence for ragged input '{name}', got `{type(data).__name__}`."
        raise TypeError(msg)
    if isinstance(data, np.ndarray) and data.ndim == 0:
        msg = f"Expected nested sequence for ragged input '{name}', got 0-D numpy array."
        raise TypeError(msg)
    if n_parent_dims == 1:
        rows = [validate_ragged_row(row, name, func_name) for row in data]
        return (len(rows),), rows
    if len(data) == 0:
        return (0,) * n_parent_dims, []
    sub_shape: tuple[int, ...] | None = None
    all_rows: list[list[Any]] = []
    for item in data:
        child_shape, child_rows = _extract_nested_rows(item, n_parent_dims - 1, name, func_name)
        if sub_shape is None:
            sub_shape = child_shape
        elif child_shape != sub_shape:
            msg = f"Inconsistent parent dimensions in '{name}': {sub_shape} vs {child_shape}."
            raise ValueError(msg)
        all_rows.extend(child_rows)
    assert sub_shape is not None
    return (len(data), *sub_shape), all_rows


def _slice_ragged_axis(
    layout: RaggedLayout,
    flat_data: np.ndarray,
    ragged_key: slice,
) -> tuple[RaggedLayout, np.ndarray]:
    new_lengths: list[int] = []
    new_errors: list[int] = []
    selected: list[npt.NDArray[np.int64]] = []
    for p in range(layout.n_parents):
        start, stop = int(layout.offsets[p]), int(layout.offsets[p + 1])
        if p in layout.error_parent_set:
            new_errors.append(p)
            new_lengths.append(1)
            selected.append(np.array([start], dtype=np.int64))
            continue
        idxs = np.array([start + j for j in range(stop - start)[ragged_key]], dtype=np.int64)
        new_lengths.append(len(idxs))
        if len(idxs) > 0:
            selected.append(idxs)
    flat_sel = np.concatenate(selected) if selected else np.empty(0, dtype=np.int64)
    new_layout = RaggedLayout.from_lengths(
        layout.parent_axes,
        layout.parent_shape,
        layout.ragged_axis,
        new_lengths,
        error_parents=new_errors,
    )
    return new_layout, flat_data[flat_sel]


@dataclass(frozen=True, slots=True)
class _RaggedLength:
    """Lightweight stub returned by ragged producer workers when rows are staged to disk."""

    length: int
    is_error: bool = False
    is_propagated: bool = False


@dataclass(frozen=True, slots=True)
class _RaggedRowResult:
    """Direct row container returned by ragged producer workers when not disk-staged."""

    items: list[Any]
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class _RaggedStoredArray:
    """Picklable reference to a stored ragged array for lazy loading in non-mapspec steps."""

    storage: StorageBase
    layout: RaggedLayout
    logical_axes: tuple[str, ...]
    extra_axes: tuple[str, ...]


def _staging_file(staging_dir: Path, output_name: str, parent_idx: int) -> Path:
    return staging_dir / f"{output_name}__{parent_idx}.cloudpickle"


def stage_ragged_row(
    staging_dir: Path,
    output_name: str,
    parent_idx: int,
    items: list[Any],
) -> None:
    """Write a producer parent's ragged row to disk staging."""
    dump(items, _staging_file(staging_dir, output_name, parent_idx))


def load_staged_ragged_row(
    staging_dir: Path,
    output_name: str,
    parent_idx: int,
) -> list[Any]:
    """Load a producer parent's ragged row from disk staging."""
    return load(_staging_file(staging_dir, output_name, parent_idx))
