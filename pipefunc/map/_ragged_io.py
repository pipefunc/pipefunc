"""Persistence, staging, and unified storage read helpers for ragged arrays."""

from __future__ import annotations

import contextlib
import hashlib
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from pipefunc._utils import dump, load, prod

from ._mapspec import _shape_to_key
from ._ragged import RaggedArray, RaggedLayout
from ._shapes import shape_is_resolved
from ._storage_array._base import StorageBase, select_by_mask

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt

    from ._types import ShapeTuple

_OFFSET_ARCHIVE_PREFIX = "ragged__"


def save_ragged_offsets(layouts: dict[str, RaggedLayout], path: Path) -> None:
    """Persist all ``RaggedLayout.offsets`` arrays into a single ``.npz`` file."""
    arrays: dict[str, Any] = {
        f"{_OFFSET_ARCHIVE_PREFIX}{name}": layout.offsets for name, layout in layouts.items()
    }
    np.savez(path, **arrays)


def load_ragged_offsets(path: Path) -> dict[str, npt.NDArray[np.int64]]:
    """Load ``RaggedLayout.offsets`` arrays from a ``.npz`` file."""
    with np.load(path) as data:
        return {
            (
                key.removeprefix(_OFFSET_ARCHIVE_PREFIX)
                if key.startswith(_OFFSET_ARCHIVE_PREFIX)
                else key
            ): np.asarray(data[key], dtype=np.int64)
            for key in data.files
        }


def _atomic_dump(obj: Any, final_path: Path, *, prefix: str = ".") -> None:
    """Atomically write ``obj`` to ``final_path`` via a sibling temporary file."""
    final_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=final_path.parent,
        prefix=prefix,
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        dump(obj, tmp_path)
        tmp_path.replace(final_path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def ragged_staging_dir(run_folder: Path, output_names: Sequence[str]) -> Path:
    """Return a dedicated staging directory under ``run_folder`` outside ``outputs/``."""
    key = "\0".join(output_names)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return run_folder / "_ragged_staging" / f"{output_names[0]}_{digest}"


def staged_parent_file(staging_dir: Path, parent_idx: int) -> Path:
    """Return the atomic staging bundle path for producer ``parent_idx``."""
    return staging_dir / f"{parent_idx}.cloudpickle"


def stage_producer_parent(
    staging_dir: Path,
    parent_idx: int,
    ragged_rows: dict[str, tuple[list[Any], bool]],
    raw_regular: dict[str, Any],
) -> None:
    """Atomically write all ragged and regular outputs for ``parent_idx`` to staging."""
    final_path = staged_parent_file(staging_dir, parent_idx)
    _atomic_dump((ragged_rows, raw_regular), final_path, prefix=f".{parent_idx}.")


def load_staged_producer_parent(
    staging_dir: Path,
    parent_idx: int,
) -> tuple[dict[str, tuple[list[Any], bool]], dict[str, Any]]:
    """Load all staged ragged and regular outputs for ``parent_idx``."""
    return load(staged_parent_file(staging_dir, parent_idx))


def _is_int_index(k: Any) -> bool:
    return isinstance(k, int | np.integer) and not isinstance(k, bool)


def _normalize_int_index(idx: int | np.integer, dim: int) -> int:
    norm = int(idx)
    if norm < 0:
        norm += dim
    if norm < 0 or norm >= dim:
        msg = f"index {idx} is out of bounds for axis with size {dim}"
        raise IndexError(msg)
    return norm


def _row_major_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def _unresolved_view_shapes(
    storage: StorageBase,
    ephemeral_errors: Mapping[int, Any] | None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    view_ext: tuple[int, ...] = tuple(0 if d == "?" else d for d in storage.shape)
    int_fill = 1 if ephemeral_errors else 0
    view_int: tuple[int, ...] = tuple(int_fill if d == "?" else d for d in storage.internal_shape)
    return view_ext, view_int


def read_ragged_storage_flat(
    storage: StorageBase,
    *,
    ephemeral_errors: Mapping[int, Any] | None = None,
    masked: bool = True,
) -> np.ndarray:
    """Read a ragged ``StorageBase`` into its flat NumPy array view.

    When ``storage.full_shape_is_resolved()`` is True, delegates directly to
    ``storage.to_array()``.

    When ``storage`` has unresolved dynamic dimensions (``"?"``):
    - ``ephemeral_errors`` holds strictly in-memory error snapshots produced
      earlier in the active run (never persisted to disk).
    - If ``ephemeral_errors`` is empty or None (e.g., no work selected, empty
      broadcast, or reloading an unresolved all-error output from disk),
      replaces ``"?"`` with ``0`` and returns an empty array (masked when
      ``masked=True``) without mutating ``storage``.
    - If ``ephemeral_errors`` is non-empty (all-error selection during an
      active run with unknown true internal width), replaces unresolved
      internal ``"?"`` dimensions with ``1`` strictly for this returned view
      without mutating ``storage``, populates the ephemeral error snapshots at
      their external indices, and leaves all other positions masked (when
      ``masked=True``) or ``None`` (when ``masked=False``).
    """
    if storage.full_shape_is_resolved():
        return storage.to_array()

    view_ext, view_int = _unresolved_view_shapes(storage, ephemeral_errors)
    view_shape: tuple[int, ...] = select_by_mask(storage.shape_mask, view_ext, view_int)

    data: np.ndarray = np.empty(view_shape, dtype=object)
    mask: np.ndarray | None = np.ones(view_shape, dtype=bool) if masked else None

    if ephemeral_errors and prod(view_shape) > 0:
        assert shape_is_resolved(storage.shape)
        int_slices = (slice(None),) * len(view_int)
        for ext_flat_idx, err in ephemeral_errors.items():
            ext_key = _shape_to_key(view_ext, ext_flat_idx)
            full_key = select_by_mask(storage.shape_mask, ext_key, int_slices)
            data[full_key] = err
            if mask is not None:
                mask[full_key] = False

    if masked:
        assert mask is not None
        return np.ma.MaskedArray(data, mask=mask, dtype=object)
    return data


def _read_unresolved_scalar_ext(
    ext_key: tuple[int | np.integer, ...],
    int_key: tuple[int | np.integer | slice, ...],
    view_ext: tuple[int, ...],
    view_int: tuple[int, ...],
    raw_int: ShapeTuple,
    *,
    ephemeral_errors: Mapping[int, Any] | None,
    masked: bool,
) -> Any:
    norm_ext = tuple(_normalize_int_index(k, d) for k, d in zip(ext_key, view_ext))
    out_int_shape: list[int] = []
    for k, d, raw_d in zip(int_key, view_int, raw_int):
        if _is_int_index(k):
            if raw_d != "?":
                _normalize_int_index(k, d)  # type: ignore[arg-type]
        else:
            assert isinstance(k, slice)
            out_int_shape.append(len(range(*k.indices(d))))

    ext_flat_idx = int(np.ravel_multi_index(norm_ext, view_ext)) if view_ext else 0
    has_err = ephemeral_errors is not None and ext_flat_idx in ephemeral_errors

    if not out_int_shape:
        if has_err:
            assert ephemeral_errors is not None
            return ephemeral_errors[ext_flat_idx]
        return np.ma.masked if masked else None

    out_shape = tuple(out_int_shape)
    data: np.ndarray = np.empty(out_shape, dtype=object)
    if has_err:
        assert ephemeral_errors is not None
        data.fill(ephemeral_errors[ext_flat_idx])
    if masked:
        mask: np.ndarray = (
            np.zeros(out_shape, dtype=bool) if has_err else np.ones(out_shape, dtype=bool)
        )
        return np.ma.MaskedArray(data, mask=mask, dtype=object)
    return data


def _build_compressed_ext_grid(
    padded_key: tuple[int | np.integer | slice | npt.NDArray[np.intp], ...],
    shape_mask: tuple[bool, ...],
    view_shape: tuple[int, ...],
    view_ext: tuple[int, ...],
    out_shape: tuple[int, ...],
) -> npt.NDArray[np.intp]:
    ext_strides = iter(_row_major_strides(view_ext))
    comp_shape: list[int] = []
    comp_key: list[int | slice | npt.NDArray[np.intp]] = []
    ext_axis_vals: list[tuple[int, npt.NDArray[np.intp]]] = []

    for ax, (k, is_ext, dim) in enumerate(zip(padded_key, shape_mask, view_shape)):
        stride = next(ext_strides) if is_ext else None
        if isinstance(k, slice):
            rng = range(*k.indices(dim))
            comp_shape.append(len(rng))
            comp_key.append(slice(None))
            if stride is not None:
                ext_axis_vals.append(
                    (ax, np.arange(rng.start, rng.stop, rng.step, dtype=np.intp) * stride),
                )
        elif _is_int_index(k):
            norm = int(k) + dim if int(k) < 0 else int(k)
            comp_shape.append(1)
            comp_key.append(0)
            if stride is not None:
                ext_axis_vals.append((ax, np.array([norm * stride], dtype=np.intp)))
        elif isinstance(k, np.ndarray) and np.issubdtype(k.dtype, np.integer):
            idx = np.asarray(k, dtype=np.intp)
            idx = np.where(idx < 0, idx + dim, idx)
            comp_shape.append(idx.size)
            comp_key.append(np.arange(idx.size, dtype=np.intp).reshape(idx.shape))
            if stride is not None:
                ext_axis_vals.append((ax, idx.ravel() * stride))
        else:
            msg = f"Unsupported index type {type(k).__name__} in read_unresolved_ragged_slice."
            raise TypeError(msg)

    comp_shape_t = tuple(comp_shape)
    comp_key_t = tuple(comp_key)
    ext_grid: npt.NDArray[np.intp] = np.zeros(out_shape, dtype=np.intp)
    for ax, vals in ext_axis_vals:
        rshape = (1,) * ax + (len(vals),) + (1,) * (len(comp_shape_t) - ax - 1)
        ext_grid = ext_grid + np.broadcast_to(vals.reshape(rshape), comp_shape_t)[comp_key_t]
    return ext_grid


def _read_unresolved_general_slice(
    padded_key: tuple[int | np.integer | slice | npt.NDArray[np.intp], ...],
    shape_mask: tuple[bool, ...],
    view_shape: tuple[int, ...],
    view_ext: tuple[int, ...],
    raw_shape: ShapeTuple,
    *,
    ephemeral_errors: Mapping[int, Any] | None,
    masked: bool,
) -> Any:
    probe_shape_list = list(view_shape)
    probe_key_list: list[int | np.integer | slice | npt.NDArray[np.intp]] = list(padded_key)
    for ax, (k, is_ext, raw_d) in enumerate(zip(padded_key, shape_mask, raw_shape)):
        if not is_ext and raw_d == "?":
            if _is_int_index(k):
                probe_key_list[ax] = 0
                probe_shape_list[ax] = max(probe_shape_list[ax], 1)
            elif isinstance(k, np.ndarray) and np.issubdtype(k.dtype, np.integer):
                probe_key_list[ax] = np.zeros_like(k)
                probe_shape_list[ax] = max(probe_shape_list[ax], 1)
    probe_shape = tuple(probe_shape_list)
    probe_key = tuple(probe_key_list)

    probe = np.broadcast_to(np.int8(0), probe_shape)[probe_key]
    out_shape = probe.shape if isinstance(probe, np.ndarray) else ()
    if not ephemeral_errors or (out_shape and prod(out_shape) == 0):
        if not out_shape:
            return np.ma.masked if masked else None
        data: np.ndarray = np.empty(out_shape, dtype=object)
        return (
            np.ma.MaskedArray(data, mask=np.ones(out_shape, dtype=bool), dtype=object)
            if masked
            else data
        )

    ext_grid = _build_compressed_ext_grid(probe_key, shape_mask, probe_shape, view_ext, out_shape)
    if not out_shape:
        ext_idx = int(np.asarray(ext_grid).item())
        if ext_idx in ephemeral_errors:
            return ephemeral_errors[ext_idx]
        return np.ma.masked if masked else None

    data = np.empty(out_shape, dtype=object)
    mask: np.ndarray | None = np.ones(out_shape, dtype=bool) if masked else None
    for out_idx, ext_flat_idx in np.ndenumerate(ext_grid):
        idx_int = int(ext_flat_idx)
        if idx_int in ephemeral_errors:
            data[out_idx] = ephemeral_errors[idx_int]
            if mask is not None:
                mask[out_idx] = False
    if masked:
        assert mask is not None
        return np.ma.MaskedArray(data, mask=mask, dtype=object)
    return data


def read_unresolved_ragged_slice(
    storage: StorageBase,
    key: tuple[int | slice | npt.NDArray[np.intp], ...],
    *,
    ephemeral_errors: Mapping[int, Any] | None = None,
    masked: bool = True,
) -> Any:
    """Read only the slice or element ``key`` from an unresolved ragged ``StorageBase``.

    Matches ``read_ragged_storage_flat(storage, ephemeral_errors=ephemeral_errors, masked=masked)[key]``
    for slice indices and known axes while avoiding placeholder bounds failures
    on unresolved internal ``"?"`` dimensions: integer (or integer-array) indices
    along an unresolved internal ``"?"`` axis are not bounds-checked against the
    presentation-only placeholder width (``0`` or ``1``), since the true internal
    extent is unknown; external axes and known integer internal axes still raise
    ``IndexError`` when out of bounds.

    Runs in O(1) when all external axes in ``key`` are integer indices (with no
    ndarray internal indices), and in O(slice size) otherwise, without allocating
    the full flat view.
    """
    if storage.full_shape_is_resolved():
        return storage.to_array()[key]

    shape_mask = storage.shape_mask
    ndim = len(shape_mask)
    if len(key) > ndim:
        msg = (
            f"too many indices for array: array is {ndim}-dimensional, but {len(key)} were indexed"
        )
        raise IndexError(msg)

    view_ext, view_int = _unresolved_view_shapes(storage, ephemeral_errors)
    padded_key: tuple[int | slice | npt.NDArray[np.intp], ...] = (
        *key,
        *(slice(None),) * (ndim - len(key)),
    )
    ext_key = tuple(k for k, m in zip(padded_key, shape_mask) if m)
    int_key = tuple(k for k, m in zip(padded_key, shape_mask) if not m)

    if all(_is_int_index(k) for k in ext_key) and not any(
        isinstance(k, np.ndarray) for k in int_key
    ):
        return _read_unresolved_scalar_ext(
            ext_key,  # type: ignore[arg-type]
            int_key,  # type: ignore[arg-type]
            view_ext,
            view_int,
            storage.internal_shape,
            ephemeral_errors=ephemeral_errors,
            masked=masked,
        )

    view_shape: tuple[int, ...] = select_by_mask(shape_mask, view_ext, view_int)
    raw_shape: ShapeTuple = select_by_mask(shape_mask, storage.shape, storage.internal_shape)
    return _read_unresolved_general_slice(
        padded_key,
        shape_mask,
        view_shape,
        view_ext,
        raw_shape,
        ephemeral_errors=ephemeral_errors,
        masked=masked,
    )


def read_ragged_storage_array(
    storage: StorageBase,
    layout: RaggedLayout,
    *,
    logical_axes: tuple[str, ...] | None = None,
    extra_axes: tuple[str, ...] | None = None,
    ephemeral_errors: Mapping[int, Any] | None = None,
    masked: bool = True,
) -> RaggedArray:
    """Read a ragged ``StorageBase`` and wrap it as a ``RaggedArray``."""
    flat = read_ragged_storage_flat(storage, ephemeral_errors=ephemeral_errors, masked=masked)
    return RaggedArray(
        flat,
        layout,
        logical_axes=logical_axes,
        extra_axes=extra_axes,
    )
