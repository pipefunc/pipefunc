"""Ragged array execution helpers (producer, consumer, and reducer steps)."""

from __future__ import annotations

import contextlib
import functools
import shutil
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import cloudpickle
import numpy as np

from pipefunc._error_handling import ErrorInfo, create_propagated_error, scan_inputs_for_errors
from pipefunc._utils import at_least_tuple, prod
from pipefunc.cache import HybridCache, to_hashable
from pipefunc.helpers import FileValue

from ._mapspec import ArraySpec, MapSpec, RaggedArrayMeta, _shape_to_key, array_shape
from ._ragged import (
    RaggedArray,
    RaggedLayout,
    _RaggedLength,
    _RaggedParentResult,
    join_ragged_layouts,
    split_ragged_logical_key,
    transpose_to_logical_order,
    validate_ragged_row,
)
from ._ragged_io import (
    load_staged_producer_parent,
    ragged_staging_dir,
    read_ragged_storage_array,
    read_ragged_storage_flat,
    read_unresolved_ragged_slice,
    stage_producer_parent,
    staged_parent_file,
)
from ._run import (
    ErrorContext,
    ErrorStub,
    _build_selected_error_context,
    _call_user,
    _existing_and_missing_indices,
    _get_or_set_cache,
    _init_result_arrays,
    _InternalShape,
    _is_error_snapshot,
    _load_data,
    _MapSpecArgs,
    _mask_fixed_axes,
    _maybe_set_internal_shape,
    _pick_output,
    _run_iteration_and_process,
    _should_scan_map_error_info,
    _update_result_array,
    _update_status_if_needed,
)
from ._run_info import _update_shape_in_store
from ._shapes import (
    external_shape_from_mask,
    internal_shape_from_mask,
    logical_shape_for_ragged,
    resolve_axis_in_mapspec,
    shape_is_resolved,
)
from ._storage_array._base import StorageBase

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from pathlib import Path

    import numpy.typing as npt

    from pipefunc import PipeFunc
    from pipefunc._pipeline._types import OUTPUT_TYPE
    from pipefunc.cache import _CacheBase

    from ._progress import Status
    from ._result import StoreType
    from ._run_info import RunInfo
    from ._types import ShapeTuple


@dataclass
class _RaggedProducerState:
    parent_axes: tuple[str, ...]
    parent_shape: tuple[int, ...]
    ragged_axis: str
    active_parents: list[int]
    staging_dir: Path | None
    already_complete: bool


@dataclass
class _RaggedConsumerState:
    layout: RaggedLayout
    flat_external_shape: ShapeTuple
    defer_subprocess_dump: bool = False


@dataclass(frozen=True)
class _RaggedSelectionPlan:
    """Picklable kwargs selector unified across ragged producer, consumer, and reducer steps."""

    mode: Literal["producer", "consumer", "reducer"]
    mapspec: MapSpec
    in_ragged_layouts: dict[str, RaggedLayout]
    in_ragged_meta: dict[str, RaggedArrayMeta]
    external_axes: tuple[str, ...]
    external_shape: tuple[int, ...]
    out_layout: RaggedLayout | None = None
    extra_external_axes: tuple[str, ...] = ()
    in_ephemeral_errors: dict[str, dict[int, Any]] = field(default_factory=dict)
    _cache: dict[tuple[str, str], Any] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_cache", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        object.__setattr__(self, "_cache", {})

    def _get_cached_flat(self, name: str, raw: StorageBase) -> np.ndarray:
        cache_key = ("flat", name)
        if cache_key not in self._cache:
            self._cache[cache_key] = (
                raw.to_array()
                if raw.full_shape_is_resolved()
                else read_ragged_storage_flat(
                    raw,
                    ephemeral_errors=self.in_ephemeral_errors.get(name),
                    masked=True,
                )
            )
        return self._cache[cache_key]

    def _unwrap_file_value(self, name: str, raw: Any) -> Any:
        if not isinstance(raw, FileValue):
            return raw
        cache_key = ("file_value", name)
        if cache_key not in self._cache:
            self._cache[cache_key] = raw.load()
        return self._cache[cache_key]

    def _axis_context(self, index: int) -> tuple[dict[str, int], tuple[int, int] | None]:
        if self.mode == "consumer":
            assert self.out_layout is not None
            flat_coords = _shape_to_key(self.external_shape, index)
            out_flat = flat_coords[0]
            extra_coords = flat_coords[1:]
            parent_flat = self.out_layout.flat_parent_for_flat(out_flat)
            local_j = out_flat - int(self.out_layout.offsets[parent_flat])
            parent_coords = _shape_to_key(self.out_layout.parent_shape, parent_flat)
            axis_idx = dict(zip(self.out_layout.parent_axes, parent_coords))
            axis_idx.update(zip(self.extra_external_axes, extra_coords))
            return axis_idx, (parent_flat, local_j)
        coords = _shape_to_key(self.external_shape, index)
        return dict(zip(self.external_axes, coords)), None

    def select(self, func: PipeFunc, kwargs: dict[str, Any], index: int) -> dict[str, Any]:
        axis_idx, consumer_ctx = self._axis_context(index)
        spec_by_name = {s.name: s for s in self.mapspec.inputs}
        selected: dict[str, Any] = {}
        for k, v in kwargs.items():
            if k not in spec_by_name:
                selected[k] = v
                continue
            spec = spec_by_name[k]
            if spec.has_ragged:
                assert consumer_ctx is not None
                assert self.out_layout is not None
                parent_flat, local_j = consumer_ctx
                raw = self._unwrap_file_value(k, v)
                get_flat = (
                    functools.partial(self._get_cached_flat, k, raw)
                    if isinstance(raw, StorageBase)
                    else None
                )
                selected[k] = _select_ragged_element_input(
                    raw,
                    spec,
                    axis_idx,
                    parent_flat=parent_flat,
                    local_j=local_j,
                    out_layout=self.out_layout,
                    in_layout=self.in_ragged_layouts[k],
                    in_meta=self.in_ragged_meta[k],
                    ephemeral_errors=self.in_ephemeral_errors.get(k),
                    get_flat=get_flat,
                )
            elif k in self.in_ragged_layouts:
                raw = self._unwrap_file_value(k, v)
                get_flat = (
                    functools.partial(self._get_cached_flat, k, raw)
                    if isinstance(raw, StorageBase)
                    else None
                )
                selected[k] = _select_ragged_slice_input(
                    raw,
                    spec,
                    axis_idx,
                    self.in_ragged_layouts[k],
                    self.in_ragged_meta[k],
                    ephemeral_errors=self.in_ephemeral_errors.get(k),
                    get_flat=get_flat,
                )
            else:
                key: Any = tuple(
                    axis_idx[ax] if ax is not None else slice(None) for ax in spec.axes
                )
                if len(key) == 1:
                    key = key[0]
                selected[k] = v[key]
        _load_data(selected)
        func._convert_lazyframe_kwargs(selected)
        return selected


# ---------------------------------------------------------------------------
# Dispatch entry points called lazily from pipefunc.map._run
# ---------------------------------------------------------------------------


def _prepare_submit_ragged_step(
    func: PipeFunc,
    kwargs: dict[str, Any],
    run_info: RunInfo,
    store: dict[str, StoreType],
    *,
    fixed_indices: dict[str, int | slice] | None,
    status: Status | None,
    return_results: bool,
    cache: _CacheBase | None = None,
) -> _MapSpecArgs | None:
    assert isinstance(func.mapspec, MapSpec)
    ms = func.mapspec
    if ms.is_ragged_producer:
        return _prepare_submit_ragged_producer(
            func,
            kwargs,
            run_info,
            store,
            fixed_indices=fixed_indices,
            status=status,
            return_results=return_results,
            cache=cache,
        )
    if ms.is_ragged_consumer:
        return _prepare_submit_ragged_consumer(
            func,
            kwargs,
            run_info,
            store,
            fixed_indices=fixed_indices,
            status=status,
            return_results=return_results,
            cache=cache,
        )
    if any(s.name in run_info.ragged_meta for s in ms.inputs):
        return _prepare_submit_ragged_reducer(
            func,
            kwargs,
            run_info,
            store,
            fixed_indices=fixed_indices,
            status=status,
            return_results=return_results,
            cache=cache,
        )
    return None


def _output_from_ragged_task(
    func: PipeFunc,
    store: dict[str, StoreType],
    args: _MapSpecArgs,
    state: _RaggedProducerState | _RaggedConsumerState,
    *,
    outputs_list: list[list[Any]],
    run_info: RunInfo,
    return_results: bool,
) -> tuple[Any, ...] | None:
    if isinstance(state, _RaggedProducerState):
        return _output_from_ragged_producer_task(
            func,
            store,
            args,
            state,
            outputs_list=outputs_list,
            run_info=run_info,
            return_results=return_results,
        )
    return _output_from_ragged_consumer_task(
        func,
        store,
        args,
        state,
        outputs_list=outputs_list,
        run_info=run_info,
        return_results=return_results,
    )


# ---------------------------------------------------------------------------
# Shared MapSpec-scoped axis resolution & input slicing helpers
# ---------------------------------------------------------------------------


def _logical_shape_for_input(
    name: str,
    kwargs: dict[str, Any],
    run_info: RunInfo,
) -> ShapeTuple:
    sh = run_info.resolved_shapes.get(name)
    if name in run_info.ragged_layouts and name in run_info.ragged_meta:
        in_meta = run_info.ragged_meta[name]
        in_layout = run_info.ragged_layouts[name]
        if sh is not None and len(sh) == 1 + len(in_meta.extra_axes):
            extra_dims: ShapeTuple = sh[1:]
        else:
            raw = kwargs[name]
            if isinstance(raw, FileValue):
                raw = raw.load()
            if isinstance(raw, RaggedArray):
                extra_dims = tuple(int(s) for s in raw.flat_data.shape[1:])
            else:
                assert isinstance(raw, StorageBase)
                extra_dims = (*raw.shape[1:], *raw.internal_shape)
        return logical_shape_for_ragged(in_meta, in_layout.parent_shape, extra_dims)
    if sh is not None:
        return sh
    raw = kwargs[name]
    if isinstance(raw, StorageBase):
        if raw.full_shape_is_resolved():
            return raw.full_shape
        return (*raw.shape, *raw.internal_shape)
    return array_shape(raw, name)


def _mapspec_input_logical_shapes(
    ms: MapSpec,
    kwargs: dict[str, Any],
    run_info: RunInfo,
) -> dict[str, ShapeTuple]:
    logical: dict[str, ShapeTuple] = {}
    for spec in ms.inputs:
        if spec.name not in logical:
            logical[spec.name] = _logical_shape_for_input(spec.name, kwargs, run_info)
    return logical


def _input_ragged_context(
    ms: MapSpec,
    run_info: RunInfo,
) -> tuple[
    dict[str, RaggedLayout],
    dict[str, RaggedArrayMeta],
    dict[str, dict[int, Any]],
]:
    in_layouts = {
        s.name: run_info.ragged_layouts[s.name]
        for s in ms.inputs
        if s.name in run_info.ragged_layouts
    }
    in_meta = {
        s.name: run_info.ragged_meta[s.name] for s in ms.inputs if s.name in run_info.ragged_meta
    }
    in_ephemeral = {
        s.name: dict(ephemeral)
        for s in ms.inputs
        if (ephemeral := run_info._ephemeral_ragged_errors.get(s.name))
    }
    return in_layouts, in_meta, in_ephemeral


def _scan_ragged_map_error_info(
    kwargs: dict[str, Any],
    run_info: RunInfo,
) -> dict[str, ErrorInfo]:
    if not run_info._ephemeral_ragged_errors:
        return scan_inputs_for_errors(kwargs)
    scan_kwargs = {
        k: (
            read_ragged_storage_flat(
                v,
                ephemeral_errors=run_info._ephemeral_ragged_errors[k],
                masked=True,
            )
            if k in run_info._ephemeral_ragged_errors and isinstance(v, StorageBase)
            else v
        )
        for k, v in kwargs.items()
    }
    return scan_inputs_for_errors(scan_kwargs)


def _empty_extra_shape(raw: StorageBase, extra_keys: tuple[int | slice, ...]) -> tuple[int, ...]:
    raw_dims = (*raw.shape, *raw.internal_shape)
    return tuple(
        0 if (d := raw_dims[1 + i]) == "?" else int(d)
        for i, k in enumerate(extra_keys)
        if isinstance(k, slice)
    )


def _select_ragged_element_input(
    raw: RaggedArray | StorageBase,
    spec: ArraySpec,
    axis_idx: dict[str, int],
    *,
    parent_flat: int,
    local_j: int,
    out_layout: RaggedLayout,
    in_layout: RaggedLayout,
    in_meta: RaggedArrayMeta,
    ephemeral_errors: Mapping[int, Any] | None = None,
    get_flat: Callable[[], np.ndarray] | None = None,
) -> Any:
    if parent_flat in out_layout.error_parent_set:
        if parent_flat not in in_layout.error_parent_set:
            return None
        in_flat = int(in_layout.offsets[parent_flat])
    else:
        in_flat = int(in_layout.offsets[parent_flat]) + local_j

    extra_keys = tuple(
        slice(None)
        if spec.axes[in_meta.logical_axes.index(e_ax)] is None
        else axis_idx[spec.axes[in_meta.logical_axes.index(e_ax)]]  # type: ignore[index]
        for e_ax in in_meta.extra_axes
    )
    flat_key: tuple[int | slice, ...] = (in_flat, *extra_keys)
    if isinstance(raw, RaggedArray):
        val = raw.flat_data[flat_key]
    elif not raw.full_shape_is_resolved():
        val = read_unresolved_ragged_slice(
            raw,
            flat_key,
            ephemeral_errors=ephemeral_errors,
            masked=True,
            flat=get_flat() if get_flat is not None else None,
        )
    else:
        val = raw[flat_key]
    rem_extra = tuple(ax for ax, ek in zip(in_meta.extra_axes, extra_keys) if isinstance(ek, slice))
    if len(rem_extra) > 1:
        rem_logical = tuple(
            in_meta.logical_axes[i]
            for i, ax in enumerate(spec.axes)
            if ax is None and in_meta.logical_axes[i] in rem_extra
        )
        val = transpose_to_logical_order(val, rem_extra, rem_logical)
    return val


def _slice_single_parent_ragged(
    raw: RaggedArray | StorageBase,
    parent_keys: tuple[int, ...],
    extra_keys: tuple[int | slice, ...],
    in_layout: RaggedLayout,
    in_meta: RaggedArrayMeta,
    *,
    rem_extra: tuple[str, ...],
    rem_logical: tuple[str, ...],
    ephemeral_errors: Mapping[int, Any] | None = None,
    get_flat: Callable[[], np.ndarray] | None = None,
) -> Any:
    parent_flat = int(np.ravel_multi_index(parent_keys, in_layout.parent_shape))
    start = int(in_layout.offsets[parent_flat])
    stop = int(in_layout.offsets[parent_flat + 1])
    if parent_flat in in_layout.error_parent_set:
        err_key: tuple[int | slice, ...] = (start, *extra_keys)
        if isinstance(raw, RaggedArray):
            err_val = raw.flat_data[err_key]
        elif not raw.full_shape_is_resolved():
            err_val = read_unresolved_ragged_slice(
                raw,
                err_key,
                ephemeral_errors=ephemeral_errors,
                masked=True,
                flat=get_flat() if get_flat is not None else None,
            )
        else:
            err_val = raw[err_key]
        if isinstance(err_val, np.ndarray) and err_val.size > 0:
            for item in err_val.flat:
                if _is_error_snapshot(item):
                    return item
        return err_val
    if isinstance(raw, RaggedArray):
        sliced = raw.flat_data[(slice(start, stop), *extra_keys)]
    elif start == stop:
        sliced = np.empty((0, *_empty_extra_shape(raw, extra_keys)), dtype=object)
    elif not raw.full_shape_is_resolved():
        sliced = read_unresolved_ragged_slice(
            raw,
            (slice(start, stop), *extra_keys),
            ephemeral_errors=ephemeral_errors,
            masked=True,
            flat=get_flat() if get_flat is not None else None,
        )
    else:
        sliced = raw[(slice(start, stop), *extra_keys)]
    return transpose_to_logical_order(sliced, (in_meta.ragged_axis, *rem_extra), rem_logical)


def _slice_multi_parent_ragged(
    raw: RaggedArray | StorageBase,
    logical_key: tuple[int | slice, ...],
    parent_keys: tuple[int | slice, ...],
    extra_keys: tuple[int | slice, ...],
    in_layout: RaggedLayout,
    *,
    rem_extra: tuple[str, ...],
    rem_logical: tuple[str, ...],
    ephemeral_errors: Mapping[int, Any] | None = None,
    get_flat: Callable[[], np.ndarray] | None = None,
) -> RaggedArray:
    if isinstance(raw, RaggedArray):
        return raw[logical_key]

    new_layout, flat_sel = in_layout.slice_parents(parent_keys)
    if len(flat_sel) == 0:
        sub_flat: np.ndarray = np.empty((0, *_empty_extra_shape(raw, extra_keys)), dtype=object)
    elif not raw.full_shape_is_resolved():
        sub_flat = read_unresolved_ragged_slice(
            raw,
            (flat_sel, *extra_keys),
            ephemeral_errors=ephemeral_errors,
            masked=True,
            flat=get_flat() if get_flat is not None else None,
        )
    elif int(flat_sel[-1]) - int(flat_sel[0]) + 1 == len(flat_sel) and (
        len(flat_sel) == 1 or bool(np.all(np.diff(flat_sel) == 1))
    ):
        sub_flat = raw[(slice(int(flat_sel[0]), int(flat_sel[-1]) + 1), *extra_keys)]
    else:
        flat_arr = get_flat() if get_flat is not None else raw.to_array()
        sub_flat = flat_arr[(flat_sel, *extra_keys)]
    return RaggedArray(
        sub_flat,
        new_layout,
        logical_axes=rem_logical,
        extra_axes=rem_extra,
    )


def _select_ragged_slice_input(
    raw: RaggedArray | StorageBase,
    spec: ArraySpec,
    axis_idx: dict[str, int],
    in_layout: RaggedLayout,
    in_meta: RaggedArrayMeta,
    *,
    ephemeral_errors: Mapping[int, Any] | None = None,
    get_flat: Callable[[], np.ndarray] | None = None,
) -> Any:
    logical_key: tuple[int | slice, ...] = tuple(
        axis_idx[ax] if ax is not None else slice(None) for ax in spec.axes
    )
    split = split_ragged_logical_key(
        logical_key,
        in_meta.logical_axes,
        in_meta.parent_axes,
        in_meta.ragged_axis,
        in_meta.extra_axes,
    )
    if all(isinstance(k, int) for k in split.parent_keys):
        int_parent_keys = tuple(k for k in split.parent_keys if isinstance(k, int))
        return _slice_single_parent_ragged(
            raw,
            int_parent_keys,
            split.extra_keys,
            in_layout,
            in_meta,
            rem_extra=split.rem_extra,
            rem_logical=split.rem_logical,
            ephemeral_errors=ephemeral_errors,
            get_flat=get_flat,
        )
    return _slice_multi_parent_ragged(
        raw,
        logical_key,
        split.parent_keys,
        split.extra_keys,
        in_layout,
        rem_extra=split.rem_extra,
        rem_logical=split.rem_logical,
        ephemeral_errors=ephemeral_errors,
        get_flat=get_flat,
    )


# ---------------------------------------------------------------------------
# Ragged producer execution
# ---------------------------------------------------------------------------


def _validate_multi_ragged_rows(
    func: PipeFunc,
    ms: MapSpec,
    ragged_rows: dict[str, tuple[list[Any], bool]],
) -> None:
    ragged_names = ms.ragged_output_names
    if len(ragged_names) <= 1:
        return
    err_outputs = [n for n in ragged_names if ragged_rows[n][1]]
    if err_outputs:
        first_err = ragged_rows[err_outputs[0]]
        for n in ragged_names:
            if not ragged_rows[n][1]:
                ragged_rows[n] = first_err
        return
    row_lens = {len(ragged_rows[n][0]) for n in ragged_names}
    if len(row_lens) > 1:
        details = ", ".join(f"{n}={len(ragged_rows[n][0])}" for n in ragged_names)
        msg = (
            f"Ragged producer '{func.__name__}' returned mismatched row lengths"
            f" for outputs sharing ragged axis '{ms.ragged_axis}*': {details}."
        )
        raise ValueError(msg)


def _pick_and_validate_ragged_producer(
    func: PipeFunc,
    ms: MapSpec,
    output: Any,
    error_handling: Literal["raise", "continue"],
) -> tuple[dict[str, tuple[list[Any], bool]], dict[str, Any]]:
    output_names = at_least_tuple(func.output_name)
    ragged_set = set(ms.ragged_output_names)
    picked = _pick_output(func, output, error_handling)
    ragged_rows: dict[str, tuple[list[Any], bool]] = {}
    raw_regular: dict[str, Any] = {}
    for name, val in zip(output_names, picked):
        if name in ragged_set:
            if _is_error_snapshot(val):
                ragged_rows[name] = ([val], True)
            else:
                ragged_rows[name] = (validate_ragged_row(val, name, func.__name__), False)
        else:
            raw_regular[name] = val

    _validate_multi_ragged_rows(func, ms, ragged_rows)
    return ragged_rows, raw_regular


@dataclass(frozen=True, slots=True)
class _PickedRaggedCache:
    output_name: OUTPUT_TYPE
    output_picker_key: Any
    ragged_rows: dict[str, tuple[list[Any], bool]]
    raw_regular: dict[str, Any]


def _output_picker_key(picker: Callable[[Any, str], Any] | None) -> Any:
    if picker is None:
        return None
    try:
        return ("cloudpickle", cloudpickle.dumps(picker))
    except Exception:  # noqa: BLE001
        return ("id", id(picker))


def _contains_iterator(obj: Any, _seen: set[int] | None = None) -> bool:
    if isinstance(obj, (str, bytes, bytearray)):
        return False
    if isinstance(obj, Iterator):
        return True
    if not isinstance(obj, (dict, list, tuple, set, frozenset)):
        return False
    seen = set() if _seen is None else _seen
    obj_id = id(obj)
    if obj_id in seen:
        return False
    seen.add(obj_id)
    if isinstance(obj, dict):
        return any(
            _contains_iterator(k, seen) or _contains_iterator(v, seen) for k, v in obj.items()
        )
    return any(_contains_iterator(item, seen) for item in obj)


def _copy_picked_ragged(
    ragged_rows: dict[str, tuple[list[Any], bool]],
    raw_regular: dict[str, Any],
) -> tuple[dict[str, tuple[list[Any], bool]], dict[str, Any]]:
    return {k: (list(rows), is_err) for k, (rows, is_err) in ragged_rows.items()}, dict(raw_regular)


def _call_and_validate_ragged_producer(
    func: PipeFunc,
    ms: MapSpec,
    selected_kwargs: dict[str, Any],
    *,
    cache: _CacheBase | None,
    ctx: ErrorContext,
    error_handling: Literal["raise", "continue"],
) -> tuple[dict[str, tuple[list[Any], bool]], dict[str, Any]]:
    if cache is None:
        raw_output = (
            create_propagated_error(ctx.error_info, func, selected_kwargs)
            if ctx.mode == "continue" and ctx.error_info
            else _call_user(func, selected_kwargs, ctx)
        )
        return _pick_and_validate_ragged_producer(func, ms, raw_output, error_handling)

    cache_key = (func._cache_id, error_handling, to_hashable(selected_kwargs))
    if cache_key in cache:
        cached = cache.get(cache_key)
        if isinstance(cached, _PickedRaggedCache):
            picker_key = _output_picker_key(func._output_picker)
            if cached.output_name == func.output_name and cached.output_picker_key == picker_key:
                return _copy_picked_ragged(cached.ragged_rows, cached.raw_regular)
        else:
            return _pick_and_validate_ragged_producer(func, ms, cached, error_handling)

    if isinstance(cache, HybridCache):
        t = time.monotonic()
    raw_output = (
        create_propagated_error(ctx.error_info, func, selected_kwargs)
        if ctx.mode == "continue" and ctx.error_info
        else _call_user(func, selected_kwargs, ctx)
    )
    has_iter = _contains_iterator(raw_output)
    ragged_rows, raw_regular = _pick_and_validate_ragged_producer(
        func,
        ms,
        raw_output,
        error_handling,
    )
    to_store: Any = (
        _PickedRaggedCache(
            output_name=func.output_name,
            output_picker_key=_output_picker_key(func._output_picker),
            ragged_rows={k: (list(rows), is_err) for k, (rows, is_err) in ragged_rows.items()},
            raw_regular=dict(raw_regular),
        )
        if has_iter
        else raw_output
    )
    if isinstance(cache, HybridCache):
        cache.put(cache_key, to_store, time.monotonic() - t)
    else:
        cache.put(cache_key, to_store)
    return ragged_rows, raw_regular


def _run_ragged_producer_iteration(
    parent_idx: int,
    *,
    func: PipeFunc,
    kwargs: dict[str, Any],
    select_plan: _RaggedSelectionPlan,
    staging_dir: Path | None,
    cache: _CacheBase | None = None,
    error_handling: Literal["raise", "continue"] = "raise",
    map_error_info: dict[str, ErrorInfo] | None = None,
) -> _RaggedLength | _RaggedParentResult:
    assert func.mapspec is not None
    ms = func.mapspec
    selected_kwargs = select_plan.select(func, kwargs, parent_idx)
    ctx = _build_selected_error_context(
        func,
        selected_kwargs,
        kwargs,
        error_handling,
        map_error_info,
    )
    ragged_rows, raw_regular = _call_and_validate_ragged_producer(
        func,
        ms,
        selected_kwargs,
        cache=cache,
        ctx=ctx,
        error_handling=error_handling,
    )
    primary_items, primary_is_err = ragged_rows[ms._primary_output.name]
    if staging_dir is not None:
        stage_producer_parent(staging_dir, parent_idx, ragged_rows, raw_regular)
        return _RaggedLength(length=len(primary_items), is_error=primary_is_err)
    return _RaggedParentResult(
        ragged_rows=ragged_rows,
        raw_regular=raw_regular,
        is_error=primary_is_err,
    )


def _validate_persisted_producer_pre(
    ms: MapSpec,
    run_info: RunInfo,
    active_parents: list[int],
    parent_shape: tuple[int, ...],
    *,
    check_recompute: bool,
) -> None:
    """Fail fast on resume if ``fixed_indices`` expands coverage or would shift persisted offsets."""
    active_set = set(active_parents)
    for name in ms.ragged_output_names:
        prior = run_info.ragged_layouts.get(name)
        if prior is None:
            continue
        if not prior.covers_parents(active_parents):
            computed_set = set(prior.computed_parents or ())
            uncomputed = [p for p in active_parents if p not in computed_set]
            msg = (
                f"Cannot resume ragged output '{name}' with expanded `fixed_indices`:"
                f" previously computed parent indices {prior.computed_parents},"
                f" but this run requests uncomputed parent index(es) {uncomputed}."
                " Re-run with `resume=False` or use a fresh `run_folder`."
            )
            raise ValueError(msg)
        if not check_recompute:
            continue
        if prior.parent_shape != parent_shape:
            msg = (
                f"Cannot resume ragged producer output '{name}': parent shape"
                f" {parent_shape} does not match persisted parent shape"
                f" {prior.parent_shape}."
            )
            raise ValueError(msg)
        prior_computed = (
            range(prior.n_parents) if prior.computed_parents is None else prior.computed_parents
        )
        dropped_nonzero = [
            p
            for p in prior_computed
            if p not in active_set and int(prior.offsets[p + 1] - prior.offsets[p]) > 0
        ]
        if dropped_nonzero:
            msg = (
                f"Cannot resume ragged producer output '{name}': recomputing only"
                f" `fixed_indices` parents {active_parents} would drop previously"
                f" computed non-empty parent(s) {dropped_nonzero} and change persisted"
                " CSR offsets, invalidating persisted downstream flat indices."
                " Persist the producer (`persist_memory=True` or disk storage),"
                " keep the same `fixed_indices`, or re-run with `resume=False`."
            )
            raise ValueError(msg)


def _validate_recomputed_producer_layout_post(
    ms: MapSpec,
    run_info: RunInfo,
    layout: RaggedLayout,
) -> RaggedLayout:
    """Verify recomputed CSR layout matches persisted layout before mutating ``run_info`` or stores."""
    for name in ms.ragged_output_names:
        prior_layout = run_info.ragged_layouts.get(name)
        if prior_layout is None:
            continue
        if (
            layout.parent_shape != prior_layout.parent_shape
            or layout.error_parents != prior_layout.error_parents
            or not np.array_equal(layout.offsets, prior_layout.offsets)
        ):
            msg = (
                f"Cannot resume ragged producer output '{name}': recomputed CSR layout"
                f" (parent_shape={layout.parent_shape}, offsets={layout.offsets.tolist()},"
                f" error_parents={layout.error_parents}) does not match persisted layout"
                f" (parent_shape={prior_layout.parent_shape},"
                f" offsets={prior_layout.offsets.tolist()},"
                f" error_parents={prior_layout.error_parents})."
                " Changing ragged offsets during resume would invalidate persisted"
                " downstream flat indices. Persist the producer (`persist_memory=True`"
                " or disk storage), keep the same `fixed_indices`, or re-run with"
                " `resume=False`."
            )
            raise ValueError(msg)
    prior_primary = run_info.ragged_layouts.get(ms.ragged_output_names[0])
    if prior_primary is not None and layout.computed_parents != prior_primary.computed_parents:
        return prior_primary
    return layout


def _prepare_submit_ragged_producer(
    func: PipeFunc,
    kwargs: dict[str, Any],
    run_info: RunInfo,
    store: dict[str, StoreType],
    *,
    fixed_indices: dict[str, int | slice] | None,
    status: Status | None,
    return_results: bool,
    cache: _CacheBase | None = None,
) -> _MapSpecArgs:
    assert func.mapspec is not None
    ms = func.mapspec
    primary = ms._primary_output
    primary_meta = run_info.ragged_meta[primary.name]
    parent_axes = primary_meta.parent_axes
    ragged_axis = primary_meta.ragged_axis
    input_logical = _mapspec_input_logical_shapes(ms, kwargs, run_info)
    raw_parent_shape = tuple(resolve_axis_in_mapspec(ms, ax, input_logical) for ax in parent_axes)
    if not shape_is_resolved(raw_parent_shape):
        msg = f"Cannot resolve parent shape {raw_parent_shape} for ragged producer `{ms}`."
        raise ValueError(msg)
    parent_shape = raw_parent_shape
    n_parents = prod(parent_shape)

    if fixed_indices is None:
        active_parents = list(range(n_parents))
    else:
        key = tuple(fixed_indices.get(ax, slice(None)) for ax in parent_axes)
        select: npt.NDArray[np.bool_] = np.zeros(parent_shape, dtype=bool)
        select[key] = True
        active_parents = [int(p) for p in np.flatnonzero(select.ravel())]

    output_names = at_least_tuple(func.output_name)
    arrays: list[StorageBase] = [store[name] for name in output_names]  # type: ignore[misc]

    already_complete = False
    if all(name in run_info.ragged_layouts for name in ms.ragged_output_names):
        layouts_ok = all(
            run_info.ragged_layouts[name].parent_shape == parent_shape
            and shape_is_resolved(store[name].shape)  # type: ignore[union-attr]
            and store[name].shape == (run_info.ragged_layouts[name].total,)  # type: ignore[union-attr]
            and not any(store[name].mask_linear())  # type: ignore[union-attr]
            for name in ms.ragged_output_names
        )
        regular_ok = all(
            all(store[name].has_index(p) for p in active_parents)  # type: ignore[union-attr]
            for name in ms.regular_output_names
        )
        already_complete = layouts_ok and regular_ok

    _validate_persisted_producer_pre(
        ms,
        run_info,
        active_parents,
        parent_shape,
        check_recompute=not already_complete,
    )

    staging_dir = (
        ragged_staging_dir(run_info.run_folder, output_names)
        if not already_complete
        and run_info.run_folder is not None
        and not return_results
        and all(arr.dump_in_subprocess for arr in arrays)
        else None
    )
    if staging_dir is not None:
        staging_dir.mkdir(parents=True, exist_ok=True)

    if already_complete:
        existing = active_parents
        missing: list[int] = []
    else:
        existing = []
        missing = []
        for p in active_parents:
            if staging_dir is not None and staged_parent_file(staging_dir, p).is_file():
                existing.append(p)
            else:
                missing.append(p)

    _update_status_if_needed(status, existing, missing)
    map_error_info = (
        _scan_ragged_map_error_info(kwargs, run_info)
        if _should_scan_map_error_info(func, run_info.error_handling)
        else None
    )
    in_ragged_layouts, in_ragged_meta, in_ephemeral = _input_ragged_context(ms, run_info)
    select_plan = _RaggedSelectionPlan(
        mode="producer",
        mapspec=ms,
        in_ragged_layouts=in_ragged_layouts,
        in_ragged_meta=in_ragged_meta,
        external_axes=parent_axes,
        external_shape=parent_shape,
        in_ephemeral_errors=in_ephemeral,
    )
    process_index = functools.partial(
        _run_ragged_producer_iteration,
        func=func,
        kwargs=kwargs,
        select_plan=select_plan,
        staging_dir=staging_dir,
        cache=cache,
        error_handling=run_info.error_handling,
        map_error_info=map_error_info,
    )
    state = _RaggedProducerState(
        parent_axes=parent_axes,
        parent_shape=parent_shape,
        ragged_axis=ragged_axis,
        active_parents=active_parents,
        staging_dir=staging_dir,
        already_complete=already_complete,
    )
    return _MapSpecArgs(
        process_index,
        existing,
        missing,
        None,
        run_info.shape_masks[func.output_name],
        arrays,
        ragged_state=state,
    )


def _load_completed_ragged_producer_outputs(
    output_names: tuple[str, ...],
    ragged_set: set[str],
    store: dict[str, StoreType],
    state: _RaggedProducerState,
    layout: RaggedLayout,
    *,
    run_info: RunInfo,
) -> tuple[Any, ...]:
    n_parents = prod(state.parent_shape)
    res_out: list[Any] = []
    for name in output_names:
        arr = store[name]
        assert isinstance(arr, StorageBase)
        if name in ragged_set:
            meta = run_info.ragged_meta[name]
            flat_data = np.empty(layout.total, dtype=object)
            for flat_idx in range(layout.total):
                flat_data[flat_idx] = arr.get_from_index(flat_idx)
            res_out.append(
                RaggedArray(
                    flat_data,
                    layout,
                    logical_axes=meta.logical_axes,
                    extra_axes=meta.extra_axes,
                ),
            )
        else:
            reg_data = np.empty(n_parents, dtype=object)
            for p in state.active_parents:
                reg_data[p] = arr.get_from_index(p)
            res_out.append(reg_data.reshape(state.parent_shape))
    return tuple(res_out)


def _collect_ragged_producer_rows(
    ms: MapSpec,
    args: _MapSpecArgs,
    state: _RaggedProducerState,
    outputs_list: list[Any],
) -> tuple[RaggedLayout, dict[str, dict[int, list[Any]]], dict[str, dict[int, Any]]]:
    n_parents = prod(state.parent_shape)
    primary_name = ms._primary_output.name
    lengths = [0] * n_parents
    error_parents: list[int] = []
    rows_by_output: dict[str, dict[int, list[Any]]] = {n: {} for n in ms.ragged_output_names}
    reg_by_output: dict[str, dict[int, Any]] = {n: {} for n in ms.regular_output_names}

    for p in args.existing:
        assert state.staging_dir is not None
        staged_ragged, _staged_regular = load_staged_producer_parent(state.staging_dir, p)
        items, is_err = staged_ragged[primary_name]
        lengths[p] = len(items)
        if is_err:
            error_parents.append(p)

    for p, entry in zip(args.missing, outputs_list):
        if isinstance(entry, _RaggedLength):
            lengths[p] = entry.length
            is_err = entry.is_error
        else:
            assert isinstance(entry, _RaggedParentResult)
            items, is_err = entry.ragged_rows[primary_name]
            lengths[p] = len(items)
            for name, (row_items, _row_err) in entry.ragged_rows.items():
                rows_by_output[name][p] = row_items
            for name, val in entry.raw_regular.items():
                reg_by_output[name][p] = val
        if is_err:
            error_parents.append(p)

    computed_parents: tuple[int, ...] | None = (
        None if len(state.active_parents) == n_parents else tuple(sorted(state.active_parents))
    )
    layout = RaggedLayout.from_lengths(
        state.parent_axes,
        state.parent_shape,
        state.ragged_axis,
        lengths,
        error_parents=error_parents,
        computed_parents=computed_parents,
    )
    return layout, rows_by_output, reg_by_output


def _dump_producer_parent(
    p: int,
    start: int,
    *,
    parent_shape: tuple[int, ...],
    ragged_stores: dict[str, StorageBase],
    regular_stores: dict[str, StorageBase],
    p_ragged: dict[str, list[Any]],
    p_regular: dict[str, Any],
    flat_results: dict[str, np.ndarray],
    reg_results: dict[str, np.ndarray],
) -> None:
    for name, arr in ragged_stores.items():
        flat_res = flat_results.get(name)
        for j, elem in enumerate(p_ragged[name]):
            flat_idx = start + j
            arr.dump((flat_idx,), elem)
            if flat_res is not None:
                flat_res[flat_idx] = elem
    if regular_stores:
        parent_key = _shape_to_key(parent_shape, p)
        for name, arr in regular_stores.items():
            val = p_regular[name]
            arr.dump(parent_key, val)
            if name in reg_results:
                reg_results[name][p] = val


def _materialize_producer_outputs(
    ms: MapSpec,
    store: dict[str, StoreType],
    state: _RaggedProducerState,
    layout: RaggedLayout,
    *,
    rows_by_output: dict[str, dict[int, list[Any]]],
    reg_by_output: dict[str, dict[int, Any]],
    run_info: RunInfo,
    return_results: bool,
) -> dict[str, RaggedArray | np.ndarray]:
    n_parents = prod(state.parent_shape)
    ragged_stores: dict[str, StorageBase] = {}
    for name in ms.ragged_output_names:
        _update_shape_in_store((layout.total,), (True,), store, name)
        arr = store[name]
        assert isinstance(arr, StorageBase)
        ragged_stores[name] = arr
    flat_results: dict[str, np.ndarray] = (
        {name: np.empty(layout.total, dtype=object) for name in ragged_stores}
        if return_results
        else {}
    )

    regular_stores: dict[str, StorageBase] = {}
    for name in ms.regular_output_names:
        arr = store[name]
        assert isinstance(arr, StorageBase)
        regular_stores[name] = arr
    reg_results: dict[str, np.ndarray] = (
        {name: np.empty(n_parents, dtype=object) for name in regular_stores}
        if return_results
        else {}
    )

    for p in state.active_parents:
        if state.staging_dir is not None:
            staged_ragged, p_regular = load_staged_producer_parent(state.staging_dir, p)
            p_ragged = {name: staged_ragged[name][0] for name in ragged_stores}
        else:
            p_ragged = {name: rows_by_output[name][p] for name in ragged_stores}
            p_regular = {name: reg_by_output[name][p] for name in regular_stores}
        _dump_producer_parent(
            p,
            int(layout.offsets[p]),
            parent_shape=state.parent_shape,
            ragged_stores=ragged_stores,
            regular_stores=regular_stores,
            p_ragged=p_ragged,
            p_regular=p_regular,
            flat_results=flat_results,
            reg_results=reg_results,
        )

    results: dict[str, RaggedArray | np.ndarray] = {
        name: RaggedArray(
            flat_res,
            layout,
            logical_axes=run_info.ragged_meta[name].logical_axes,
            extra_axes=run_info.ragged_meta[name].extra_axes,
        )
        for name, flat_res in flat_results.items()
    }
    for name, reg_res in reg_results.items():
        results[name] = reg_res.reshape(state.parent_shape)
    return results


def _cleanup_staging_dir(staging_dir: Path | None) -> None:
    if staging_dir is None or not staging_dir.exists():
        return
    shutil.rmtree(staging_dir, ignore_errors=True)
    with contextlib.suppress(OSError):
        staging_dir.parent.rmdir()


def _output_from_ragged_producer_task(
    func: PipeFunc,
    store: dict[str, StoreType],
    args: _MapSpecArgs,
    state: _RaggedProducerState,
    *,
    outputs_list: list[Any],
    run_info: RunInfo,
    return_results: bool,
) -> tuple[Any, ...] | None:
    assert func.mapspec is not None
    ms = func.mapspec
    output_names = at_least_tuple(func.output_name)
    ragged_set = set(ms.ragged_output_names)

    if state.already_complete:
        if run_info.run_folder is not None:
            _cleanup_staging_dir(ragged_staging_dir(run_info.run_folder, output_names))
        layout = run_info.ragged_layouts[ms._primary_output.name]
        run_info.register_ragged_layout(ms.ragged_output_names, layout, store, dump=False)
        if not return_results:
            return None
        return _load_completed_ragged_producer_outputs(
            output_names,
            ragged_set,
            store,
            state,
            layout,
            run_info=run_info,
        )

    layout, rows_by_output, reg_by_output = _collect_ragged_producer_rows(
        ms,
        args,
        state,
        outputs_list,
    )
    try:
        layout = _validate_recomputed_producer_layout_post(ms, run_info, layout)
    except ValueError:
        _cleanup_staging_dir(state.staging_dir)
        raise
    materialized = _materialize_producer_outputs(
        ms,
        store,
        state,
        layout,
        rows_by_output=rows_by_output,
        reg_by_output=reg_by_output,
        run_info=run_info,
        return_results=return_results,
    )

    run_info.register_ragged_layout(
        ms.ragged_output_names,
        layout,
        store,
        full_shapes=dict.fromkeys(ms.ragged_output_names, (layout.total,)),
    )
    _cleanup_staging_dir(state.staging_dir)

    if not return_results:
        return None
    return tuple(materialized[name] for name in output_names)


# ---------------------------------------------------------------------------
# Ragged consumer execution
# ---------------------------------------------------------------------------


def _dump_ragged_consumer_error_with_internal_shape(
    array: StorageBase,
    output: Any,
    *,
    output_key: tuple[int, ...],
    index: int,
    in_post_process: bool,
    defer_dump: bool = False,
) -> tuple[bool, bool]:
    if not array.full_shape_is_resolved():
        return False, False
    dump_val: Any = np.full(array.resolved_internal_shape, output, dtype=object)
    should_dump = (
        array.dump_in_subprocess
        if not in_post_process
        else (defer_dump or not array.dump_in_subprocess or not array.has_index(index))
    )
    if should_dump:
        array.dump(output_key, dump_val)
        return True, True
    return False, in_post_process


def _update_array_ragged_consumer(
    arrays: Sequence[StorageBase],
    shape: ShapeTuple,
    shape_mask: tuple[bool, ...],
    index: int,
    outputs: Iterable[Any],
    *,
    in_post_process: bool,
    defer_dump: bool = False,
) -> bool:
    if defer_dump and not in_post_process:
        return False
    output_key: tuple[int, ...] | None = None
    all_dumped = True
    any_dumped = False
    for array, _output in zip(arrays, outputs):
        if (
            not array.full_shape_is_resolved()
            and not _is_error_snapshot(_output)
            and not isinstance(_output, ErrorStub)
        ):
            _maybe_set_internal_shape(_output, array)
        if output_key is None:
            external_shape = external_shape_from_mask(shape, shape_mask)
            output_key = _shape_to_key(external_shape, index)  # type: ignore[arg-type]
        if array.internal_shape and _is_error_snapshot(_output):
            dumped, ok = _dump_ragged_consumer_error_with_internal_shape(
                array,
                _output,
                output_key=output_key,
                index=index,
                in_post_process=in_post_process,
                defer_dump=defer_dump,
            )
            any_dumped |= dumped
            all_dumped &= ok
            continue
        if (defer_dump and in_post_process) or (array.dump_in_subprocess ^ in_post_process):
            array.dump(output_key, _output)
            any_dumped = True
        elif not in_post_process:
            all_dumped = False
    return any_dumped and all_dumped


def _run_ragged_consumer_iteration(
    index: int,
    *,
    func: PipeFunc,
    kwargs: dict[str, Any],
    select_plan: _RaggedSelectionPlan,
    shape: ShapeTuple,
    shape_mask: tuple[bool, ...],
    arrays: Sequence[StorageBase],
    cache: _CacheBase | None = None,
    error_handling: Literal["raise", "continue"] = "raise",
    map_error_info: dict[str, ErrorInfo] | None = None,
    return_results: bool = True,
    defer_dump: bool = False,
) -> tuple[Any, ...]:
    selected_kwargs = select_plan.select(func, kwargs, index)
    ctx = _build_selected_error_context(
        func,
        selected_kwargs,
        kwargs,
        error_handling,
        map_error_info,
    )
    output = _get_or_set_cache(func, selected_kwargs, cache, ctx, error_handling)
    outputs = _pick_output(func, output, error_handling)
    has_dumped = _update_array_ragged_consumer(
        arrays,
        shape,
        shape_mask,
        index,
        outputs,
        in_post_process=False,
        defer_dump=defer_dump,
    )
    if has_dumped and not return_results:
        return _InternalShape.from_outputs(outputs)
    return outputs


def _mask_fixed_axes_ragged_consumer(
    fixed_indices: dict[str, int | slice] | None,
    layout: RaggedLayout,
    meta: RaggedArrayMeta,
    flat_external_shape: tuple[int, ...],
) -> np.flatiter[npt.NDArray[np.bool_]] | None:
    if fixed_indices is None:
        return None
    parent_key = tuple(fixed_indices.get(ax, slice(None)) for ax in layout.parent_axes)
    parent_mask: npt.NDArray[np.bool_] = np.zeros(layout.parent_shape, dtype=bool)
    parent_mask[parent_key] = True
    flat_mask: npt.NDArray[np.bool_] = np.repeat(parent_mask.ravel(), layout.flat_lengths)

    if not meta.extra_external_axes:
        return flat_mask.flat

    extra_shape = flat_external_shape[1:]
    extra_key = tuple(fixed_indices.get(ax, slice(None)) for ax in meta.extra_external_axes)
    extra_mask: npt.NDArray[np.bool_] = np.zeros(extra_shape, dtype=bool)
    extra_mask[extra_key] = True
    broadcast_flat = flat_mask.reshape((layout.total,) + (1,) * len(extra_shape))
    select = broadcast_flat & extra_mask[None, ...]
    return select.flat


def _consumer_has_zero_selected_work_unresolved(
    layout: RaggedLayout,
    meta: RaggedArrayMeta,
    extra_dims: ShapeTuple,
    fixed_indices: dict[str, int | slice] | None,
) -> bool:
    if layout.total == 0 or any(isinstance(d, int) and d == 0 for d in extra_dims):
        return True
    if fixed_indices is None:
        return False
    parent_key = tuple(fixed_indices.get(ax, slice(None)) for ax in layout.parent_axes)
    parent_mask: npt.NDArray[np.bool_] = np.zeros(layout.parent_shape, dtype=bool)
    parent_mask[parent_key] = True
    if not np.any(np.repeat(parent_mask.ravel(), layout.flat_lengths)):
        return True
    for ax, dim in zip(meta.extra_external_axes, extra_dims):
        if isinstance(dim, int) and ax in fixed_indices:
            sel = fixed_indices[ax]
            if isinstance(sel, slice) and len(range(dim)[sel]) == 0:
                return True
    return False


def _prepare_submit_ragged_consumer(
    func: PipeFunc,
    kwargs: dict[str, Any],
    run_info: RunInfo,
    store: dict[str, StoreType],
    *,
    fixed_indices: dict[str, int | slice] | None,
    status: Status | None,
    return_results: bool,
    cache: _CacheBase | None = None,
) -> _MapSpecArgs:
    assert func.mapspec is not None
    ms = func.mapspec
    ragged_in_specs = [s for s in ms.inputs if s.has_ragged]
    primary_meta = run_info.ragged_meta[ms.outputs[0].name]
    out_layout = join_ragged_layouts(
        [s.name for s in ragged_in_specs],
        [run_info.ragged_layouts[s.name] for s in ragged_in_specs],
        parent_axes=primary_meta.parent_axes,
        ragged_axis=primary_meta.ragged_axis,
        context=str(ms),
    )

    input_logical = _mapspec_input_logical_shapes(ms, kwargs, run_info)
    raw_extra_dims = tuple(
        resolve_axis_in_mapspec(ms, ax, input_logical) for ax in primary_meta.extra_external_axes
    )
    flat_external_shape: ShapeTuple = (out_layout.total, *raw_extra_dims)
    output_names = at_least_tuple(func.output_name)
    per_output_shapes: dict[str, ShapeTuple] = {}
    for name in ms.output_names:
        name_mask = run_info.shape_masks[name]
        name_int = internal_shape_from_mask(run_info.resolved_shapes[name], name_mask)
        per_output_shapes[name] = (*flat_external_shape, *name_int)

    mask = run_info.shape_masks[func.output_name]
    full_shape = per_output_shapes[ms.outputs[0].name]

    run_info.register_ragged_layout(
        ms.output_names,
        out_layout,
        store,
        full_shapes=per_output_shapes,
    )

    arrays: list[StorageBase] = [store[name] for name in output_names]  # type: ignore[misc]

    if shape_is_resolved(flat_external_shape):
        fixed_mask = _mask_fixed_axes_ragged_consumer(
            fixed_indices,
            out_layout,
            primary_meta,
            flat_external_shape,
        )
        existing, missing = _existing_and_missing_ragged_consumer_indices(
            arrays,
            fixed_mask,
        )
        resolved_ext_shape: tuple[int, ...] = flat_external_shape
    elif _consumer_has_zero_selected_work_unresolved(
        out_layout,
        primary_meta,
        raw_extra_dims,
        fixed_indices,
    ):
        existing, missing = [], []
        resolved_ext_shape = tuple(0 if d == "?" else d for d in flat_external_shape)
    else:
        msg = f"Cannot resolve external shape {flat_external_shape} for ragged consumer `{ms}`."
        raise ValueError(msg)

    _update_status_if_needed(status, existing, missing)

    map_error_info = (
        _scan_ragged_map_error_info(kwargs, run_info)
        if _should_scan_map_error_info(func, run_info.error_handling)
        else None
    )
    in_ragged_layouts, in_ragged_meta, in_ephemeral = _input_ragged_context(ms, run_info)
    select_plan = _RaggedSelectionPlan(
        mode="consumer",
        mapspec=ms,
        in_ragged_layouts=in_ragged_layouts,
        in_ragged_meta=in_ragged_meta,
        external_axes=(),
        external_shape=resolved_ext_shape,
        out_layout=out_layout,
        extra_external_axes=primary_meta.extra_external_axes,
        in_ephemeral_errors=in_ephemeral,
    )
    defer_subprocess_dump = any(
        not shape_is_resolved(arr.internal_shape) and hasattr(arr, "_ensure_initialized")
        for arr in arrays
    )
    process_index = functools.partial(
        _run_ragged_consumer_iteration,
        func=func,
        kwargs=kwargs,
        select_plan=select_plan,
        shape=full_shape,
        shape_mask=mask,
        arrays=arrays,
        cache=cache,
        error_handling=run_info.error_handling,
        map_error_info=map_error_info,
        return_results=return_results,
        defer_dump=defer_subprocess_dump,
    )
    state = _RaggedConsumerState(
        layout=out_layout,
        flat_external_shape=flat_external_shape,
        defer_subprocess_dump=defer_subprocess_dump,
    )
    return _MapSpecArgs(
        process_index,
        existing,
        missing,
        None,
        mask,
        arrays,
        ragged_state=state,
    )


def _existing_and_missing_ragged_consumer_indices(
    arrays: Sequence[StorageBase],
    fixed_mask: np.flatiter[npt.NDArray[np.bool_]] | None,
) -> tuple[list[int], list[int]]:
    masks: list[list[bool]] = [
        arr.mask_linear() if arr.full_shape_is_resolved() else [True] * prod(arr.resolved_shape)
        for arr in arrays
    ]
    existing: list[int] = []
    missing: list[int] = []
    for i, mask_values in enumerate(zip(*masks)):
        if fixed_mask is not None and not next(fixed_mask):
            continue
        if any(mask_values):
            missing.append(i)
        else:
            existing.append(i)
    return existing, missing


def _try_resolve_consumer_array_shape(
    arr: StorageBase,
    out_i: int,
    outputs_list: list[list[Any]],
    existing: list[int],
) -> None:
    """Resolve ``arr.internal_shape`` strictly from real non-error outputs (never guessing)."""
    if not shape_is_resolved(arr.internal_shape):
        resolved = False
        for outputs in outputs_list:
            candidate = outputs[out_i]
            if not _is_error_snapshot(candidate) and not isinstance(candidate, ErrorStub):
                _maybe_set_internal_shape(candidate, arr)
                resolved = True
                break
        if not resolved:
            for index in existing:
                if arr.has_index(index):
                    candidate = arr.get_from_index(index)
                    if not _is_error_snapshot(candidate):
                        _maybe_set_internal_shape(candidate, arr)
                        resolved = True
                        break
        if not resolved:
            return
    arr._is_resolved = False
    for attr in ("resolved_internal_shape", "full_shape"):
        arr.__dict__.pop(attr, None)
    if arr.full_shape_is_resolved() and hasattr(arr, "_ensure_initialized"):
        arr._ensure_initialized()


def _finalize_resolved_ragged_consumer_output(
    func: PipeFunc,
    name: str,
    out_i: int,
    arr: StorageBase,
    *,
    args: _MapSpecArgs,
    state: _RaggedConsumerState,
    outputs_list: list[list[Any]],
    run_info: RunInfo,
    return_results: bool,
) -> RaggedArray | None:
    arr_full_shape = arr.full_shape
    res_arr = np.empty(prod(arr_full_shape), dtype=object) if return_results else None
    for index, outputs in zip(args.missing, outputs_list):
        val = outputs[out_i]
        if res_arr is not None:
            norm_val = (
                np.full(arr.resolved_internal_shape, val, dtype=object)
                if arr.internal_shape and _is_error_snapshot(val)
                else val
            )
            _update_result_array(
                [res_arr],
                index,
                [norm_val],
                arr_full_shape,
                arr.shape_mask,
                func,
            )
        _update_array_ragged_consumer(
            (arr,),
            arr_full_shape,
            arr.shape_mask,
            index,
            [val],
            in_post_process=True,
            defer_dump=state.defer_subprocess_dump,
        )
    if res_arr is not None:
        for index in args.existing:
            existing_val = arr.get_from_index(index)
            _update_result_array(
                [res_arr],
                index,
                [existing_val],
                arr_full_shape,
                arr.shape_mask,
                func,
            )
        meta = run_info.ragged_meta[name]
        return RaggedArray(
            res_arr.reshape(arr_full_shape),
            state.layout,
            logical_axes=meta.logical_axes,
            extra_axes=meta.extra_axes,
        )
    return None


def _output_from_ragged_consumer_task(
    func: PipeFunc,
    store: dict[str, StoreType],
    args: _MapSpecArgs,
    state: _RaggedConsumerState,
    *,
    outputs_list: list[list[Any]],
    run_info: RunInfo,
    return_results: bool,
) -> tuple[RaggedArray, ...] | None:
    output_names = at_least_tuple(func.output_name)
    arrays: tuple[StorageBase, ...] = tuple(store[name] for name in output_names)  # type: ignore[misc]

    if not args.missing and not args.existing:
        full_shapes: dict[str, ShapeTuple] = {
            name: (*state.flat_external_shape, *arr.internal_shape)
            for name, arr in zip(output_names, arrays)
        }
        run_info.register_ragged_layout(
            output_names,
            state.layout,
            store,
            full_shapes=full_shapes,
        )
        if not return_results:
            return None
        empty_results: list[RaggedArray] = []
        for name, arr in zip(output_names, arrays):
            meta = run_info.ragged_meta[name]
            flat = (
                np.empty(arr.full_shape, dtype=object)
                if arr.full_shape_is_resolved()
                else read_ragged_storage_flat(arr, ephemeral_errors=None, masked=False)
            )
            empty_results.append(
                RaggedArray(
                    flat,
                    state.layout,
                    logical_axes=meta.logical_axes,
                    extra_axes=meta.extra_axes,
                ),
            )
        return tuple(empty_results)

    full_shapes = {}
    result_objects: list[RaggedArray] = []

    for out_i, (name, arr) in enumerate(zip(output_names, arrays)):
        _try_resolve_consumer_array_shape(arr, out_i, outputs_list, args.existing)
        if arr.full_shape_is_resolved():
            ra = _finalize_resolved_ragged_consumer_output(
                func,
                name,
                out_i,
                arr,
                args=args,
                state=state,
                outputs_list=outputs_list,
                run_info=run_info,
                return_results=return_results,
            )
            run_info._ephemeral_ragged_errors.pop(name, None)
            full_shapes[name] = arr.full_shape
            if ra is not None:
                result_objects.append(ra)
        else:
            new_errors = {
                index: outputs[out_i] for index, outputs in zip(args.missing, outputs_list)
            }
            assert all(_is_error_snapshot(v) for v in new_errors.values())
            run_info._ephemeral_ragged_errors[name] = new_errors
            full_shapes[name] = (*state.flat_external_shape, *arr.internal_shape)
            if return_results:
                meta = run_info.ragged_meta[name]
                result_objects.append(
                    read_ragged_storage_array(
                        arr,
                        state.layout,
                        logical_axes=meta.logical_axes,
                        extra_axes=meta.extra_axes,
                        ephemeral_errors=new_errors,
                        masked=False,
                    ),
                )

    run_info.register_ragged_layout(
        output_names,
        state.layout,
        store,
        full_shapes=full_shapes,
    )

    if not return_results:
        return None
    return tuple(result_objects)


# ---------------------------------------------------------------------------
# Ragged reducer execution (regular MapSpec slicing ragged inputs)
# ---------------------------------------------------------------------------


def _prepare_submit_ragged_reducer(
    func: PipeFunc,
    kwargs: dict[str, Any],
    run_info: RunInfo,
    store: dict[str, StoreType],
    *,
    fixed_indices: dict[str, int | slice] | None,
    status: Status | None,
    return_results: bool,
    cache: _CacheBase | None = None,
) -> _MapSpecArgs:
    assert isinstance(func.mapspec, MapSpec)
    ms = func.mapspec
    shape = run_info.resolved_shapes[func.output_name]
    mask = run_info.shape_masks[func.output_name]
    external_shape = external_shape_from_mask(shape, mask)
    if not shape_is_resolved(external_shape):
        msg = f"Cannot resolve external shape {external_shape} for ragged reducer `{ms}`."
        raise ValueError(msg)
    external_axes = tuple(ax for ax, m in zip(ms.output_indices, mask) if m)

    arrays: list[StorageBase] = [store[name] for name in at_least_tuple(func.output_name)]  # type: ignore[misc]
    result_arrays = _init_result_arrays(func.output_name, shape, return_results)
    map_error_info = (
        _scan_ragged_map_error_info(kwargs, run_info)
        if _should_scan_map_error_info(func, run_info.error_handling)
        else None
    )
    in_ragged_layouts, in_ragged_meta, in_ephemeral = _input_ragged_context(ms, run_info)
    select_plan = _RaggedSelectionPlan(
        mode="reducer",
        mapspec=ms,
        in_ragged_layouts=in_ragged_layouts,
        in_ragged_meta=in_ragged_meta,
        external_axes=external_axes,
        external_shape=external_shape,
        in_ephemeral_errors=in_ephemeral,
    )
    process_index = functools.partial(
        _run_iteration_and_process,
        func=func,
        kwargs=kwargs,
        shape=shape,
        shape_mask=mask,
        arrays=arrays,
        cache=cache,
        error_handling=run_info.error_handling,
        map_error_info=map_error_info,
        return_results=return_results,
        select_plan=select_plan,
    )
    fixed_mask = _mask_fixed_axes(fixed_indices, ms, shape, mask)
    existing, missing = _existing_and_missing_indices(arrays, fixed_mask)  # type: ignore[arg-type]
    _update_status_if_needed(status, existing, missing)
    return _MapSpecArgs(process_index, existing, missing, result_arrays, mask, arrays)
