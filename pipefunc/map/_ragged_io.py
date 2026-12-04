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

_OFFSET_ARCHIVE_PREFIX = "ragged__"
_PENDING_ERRORS_DIR = "_ragged_pending_errors"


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


def _staging_file(staging_dir: Path, output_name: str, parent_idx: int) -> Path:
    return staging_dir / output_name / f"{parent_idx}.cloudpickle"


def stage_ragged_row(
    staging_dir: Path,
    output_name: str,
    parent_idx: int,
    items: list[Any],
) -> None:
    """Atomically write a producer parent's ragged row to disk staging."""
    final_path = _staging_file(staging_dir, output_name, parent_idx)
    _atomic_dump(items, final_path, prefix=f".{parent_idx}.")


def load_staged_ragged_row(
    staging_dir: Path,
    output_name: str,
    parent_idx: int,
) -> list[Any]:
    """Load a producer parent's ragged row from disk staging."""
    return load(_staging_file(staging_dir, output_name, parent_idx))


def _pending_errors_file(run_folder: Path, output_name: str) -> Path:
    return run_folder / _PENDING_ERRORS_DIR / f"{output_name}.cloudpickle"


def save_pending_ragged_errors(
    run_folder: Path,
    output_name: str,
    errors: Mapping[int, Any],
) -> None:
    """Atomically persist pending unresolved-shape error snapshots for ``output_name``."""
    if not errors:
        delete_pending_ragged_errors(run_folder, output_name)
        return
    final_path = _pending_errors_file(run_folder, output_name)
    _atomic_dump(dict(errors), final_path, prefix=f".{output_name}.")


def delete_pending_ragged_errors(run_folder: Path, output_name: str) -> None:
    """Remove persisted pending unresolved-shape error snapshots for ``output_name``."""
    path = _pending_errors_file(run_folder, output_name)
    with contextlib.suppress(FileNotFoundError):
        path.unlink()
    with contextlib.suppress(OSError):
        path.parent.rmdir()


def load_all_pending_ragged_errors(run_folder: Path) -> dict[str, dict[int, Any]]:
    """Load all persisted pending unresolved-shape error snapshots under ``run_folder``."""
    pending_dir = run_folder / _PENDING_ERRORS_DIR
    if not pending_dir.is_dir():
        return {}
    result: dict[str, dict[int, Any]] = {}
    for path in sorted(pending_dir.glob("*.cloudpickle")):
        loaded = load(path)
        if isinstance(loaded, dict) and loaded:
            result[path.stem] = {int(k): v for k, v in loaded.items()}
    return result


def read_ragged_storage_flat(
    storage: StorageBase,
    *,
    pending_errors: Mapping[int, Any] | None = None,
    masked: bool = True,
) -> np.ndarray:
    """Read a ragged ``StorageBase`` into its flat NumPy array view.

    When ``storage.full_shape_is_resolved()`` is True, delegates directly to
    ``storage.to_array()``.

    When ``storage`` has unresolved dynamic dimensions (``"?"``):
    - If ``pending_errors`` is empty or None (no work selected / empty broadcast),
      replaces ``"?"`` with ``0`` and returns an empty array (masked when
      ``masked=True``) without mutating ``storage``.
    - If ``pending_errors`` is non-empty (all-error selection with unknown true
      internal width), replaces unresolved internal ``"?"`` dimensions with ``1``
      strictly for this returned view without mutating ``storage``, populates the
      pending error snapshots at their external indices, and leaves all other
      positions masked (when ``masked=True``) or ``None`` (when ``masked=False``).
    """
    if storage.full_shape_is_resolved():
        return storage.to_array()

    has_pending = bool(pending_errors)
    view_ext: tuple[int, ...] = tuple(0 if d == "?" else d for d in storage.shape)
    int_fill = 1 if has_pending else 0
    view_int: tuple[int, ...] = tuple(int_fill if d == "?" else d for d in storage.internal_shape)
    view_shape: tuple[int, ...] = select_by_mask(storage.shape_mask, view_ext, view_int)

    data: np.ndarray = np.empty(view_shape, dtype=object)
    mask: np.ndarray | None = np.ones(view_shape, dtype=bool) if masked else None

    if has_pending and pending_errors is not None and prod(view_shape) > 0:
        assert shape_is_resolved(storage.shape)
        int_slices = (slice(None),) * len(view_int)
        for ext_flat_idx, err in pending_errors.items():
            ext_key = _shape_to_key(view_ext, ext_flat_idx)
            full_key = select_by_mask(storage.shape_mask, ext_key, int_slices)
            data[full_key] = err
            if mask is not None:
                mask[full_key] = False

    if masked:
        assert mask is not None
        return np.ma.MaskedArray(data, mask=mask, dtype=object)
    return data


def read_ragged_storage_array(
    storage: StorageBase,
    layout: RaggedLayout,
    *,
    logical_axes: tuple[str, ...] | None = None,
    extra_axes: tuple[str, ...] | None = None,
    pending_errors: Mapping[int, Any] | None = None,
    masked: bool = True,
) -> RaggedArray:
    """Read a ragged ``StorageBase`` and wrap it as a ``RaggedArray``."""
    flat = read_ragged_storage_flat(storage, pending_errors=pending_errors, masked=masked)
    return RaggedArray(
        flat,
        layout,
        logical_axes=logical_axes,
        extra_axes=extra_axes,
    )
