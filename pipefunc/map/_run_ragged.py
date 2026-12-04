"""Ragged array execution helpers (producer, consumer, and reducer steps)."""

from __future__ import annotations

import contextlib
import functools
import shutil
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from pipefunc._error_handling import ErrorInfo, create_propagated_error, scan_inputs_for_errors
from pipefunc._utils import at_least_tuple, prod
from pipefunc.cache import HybridCache, to_hashable
from pipefunc.exceptions import PropagatedErrorSnapshot

from ._mapspec import ArraySpec, MapSpec, RaggedArrayMeta, _shape_to_key, array_shape
from ._ragged import (
    RaggedArray,
    RaggedLayout,
    _RaggedLength,
    _RaggedRowResult,
    join_ragged_layouts,
    split_ragged_logical_key,
    transpose_to_logical_order,
    validate_ragged_row,
)
from ._ragged_io import (
    _staging_file,
    load_staged_ragged_row,
    ragged_staging_dir,
    read_ragged_storage_array,
    read_ragged_storage_flat,
    stage_ragged_row,
)
from ._run import (
    _CTX_RAISE,
    _EVALUATED_RESOURCES,
    ErrorContext,
    ErrorStub,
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
    _prepare_execution_environment,
    _should_scan_map_error_info,
    _try_shape,
    _update_array,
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
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

    import numpy.typing as npt

    from pipefunc import PipeFunc
    from pipefunc.cache import _CacheBase

    from ._progress import Status
    from ._result import StoreType
    from ._run_info import RunInfo
    from ._types import ShapeTuple


@dataclass(frozen=True, slots=True)
class _CachedRaggedOutputs:
    """Replayable picked and validated outputs cached for a ragged producer iteration."""

    ragged_rows: dict[str, tuple[list[Any], bool]]
    raw_regular: dict[str, Any]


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
    in_pending_errors: dict[str, dict[int, Any]] = field(default_factory=dict)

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
                selected[k] = _select_ragged_element_input(
                    v,
                    spec,
                    axis_idx,
                    parent_flat=parent_flat,
                    local_j=local_j,
                    out_layout=self.out_layout,
                    in_layout=self.in_ragged_layouts[k],
                    in_meta=self.in_ragged_meta[k],
                    pending_errors=self.in_pending_errors.get(k),
                )
            elif k in self.in_ragged_layouts:
                selected[k] = _select_ragged_slice_input(
                    v,
                    spec,
                    axis_idx,
                    self.in_ragged_layouts[k],
                    self.in_ragged_meta[k],
                    pending_errors=self.in_pending_errors.get(k),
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


def _mapspec_input_logical_shapes(
    ms: MapSpec,
    kwargs: dict[str, Any],
    run_info: RunInfo,
) -> dict[str, ShapeTuple]:
    logical: dict[str, ShapeTuple] = {}
    for spec in ms.inputs:
        name = spec.name
        if name in logical:
            continue
        if name in run_info.ragged_layouts and name in run_info.ragged_meta:
            in_meta = run_info.ragged_meta[name]
            in_layout = run_info.ragged_layouts[name]
            sh = run_info.resolved_shapes.get(name)
            if sh is not None and len(sh) == 1 + len(in_meta.extra_axes):
                extra_dims: ShapeTuple = sh[1:]
            else:
                raw = kwargs[name]
                if isinstance(raw, RaggedArray):
                    extra_dims = tuple(int(s) for s in raw.flat_data.shape[1:])
                else:
                    assert isinstance(raw, StorageBase)
                    extra_dims = (*raw.shape[1:], *raw.internal_shape)
            logical[name] = logical_shape_for_ragged(in_meta, in_layout.parent_shape, extra_dims)
        else:
            sh = run_info.resolved_shapes.get(name)
            if sh is not None:
                logical[name] = sh
            else:
                raw = kwargs[name]
                if isinstance(raw, StorageBase):
                    logical[name] = (
                        raw.full_shape
                        if raw.full_shape_is_resolved()
                        else (*raw.shape, *raw.internal_shape)
                    )
                else:
                    logical[name] = array_shape(raw, name)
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
    in_pending = {
        s.name: dict(pending)
        for s in ms.inputs
        if (pending := run_info.pending_ragged_errors.get(s.name))
    }
    return in_layouts, in_meta, in_pending


def _scan_ragged_map_error_info(
    kwargs: dict[str, Any],
    run_info: RunInfo,
) -> dict[str, ErrorInfo]:
    if not run_info.pending_ragged_errors:
        return scan_inputs_for_errors(kwargs)
    scan_kwargs = {
        k: (
            read_ragged_storage_flat(
                v,
                pending_errors=run_info.pending_ragged_errors[k],
                masked=True,
            )
            if k in run_info.pending_ragged_errors and isinstance(v, StorageBase)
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
    pending_errors: Mapping[int, Any] | None = None,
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
        val = read_ragged_storage_flat(raw, pending_errors=pending_errors, masked=True)[flat_key]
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
    pending_errors: Mapping[int, Any] | None = None,
) -> Any:
    parent_flat = int(np.ravel_multi_index(parent_keys, in_layout.parent_shape))
    start = int(in_layout.offsets[parent_flat])
    stop = int(in_layout.offsets[parent_flat + 1])
    if parent_flat in in_layout.error_parent_set:
        err_key: tuple[int | slice, ...] = (start, *extra_keys)
        if isinstance(raw, RaggedArray):
            err_val = raw.flat_data[err_key]
        elif not raw.full_shape_is_resolved():
            err_val = read_ragged_storage_flat(
                raw,
                pending_errors=pending_errors,
                masked=True,
            )[err_key]
        else:
            err_val = raw[err_key]
        if isinstance(err_val, np.ndarray) and err_val.size > 0:
            for item in err_val.flat:
                if _is_error_snapshot(item):
                    return item
        return err_val
    if isinstance(raw, RaggedArray):
        sliced = raw.flat_data[(slice(start, stop), *extra_keys)]
    elif not raw.full_shape_is_resolved():
        flat_view = read_ragged_storage_flat(raw, pending_errors=pending_errors, masked=True)
        sliced = flat_view[(slice(start, stop), *extra_keys)]
    elif start == stop:
        sliced = np.empty((0, *_empty_extra_shape(raw, extra_keys)), dtype=object)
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
    pending_errors: Mapping[int, Any] | None = None,
) -> RaggedArray:
    if isinstance(raw, RaggedArray):
        return raw[logical_key]

    new_layout, flat_sel = in_layout.slice_parents(parent_keys)
    if not raw.full_shape_is_resolved():
        flat_view = read_ragged_storage_flat(raw, pending_errors=pending_errors, masked=True)
        sub_flat: np.ndarray = flat_view[(flat_sel, *extra_keys)]
    elif len(flat_sel) == 0:
        sub_flat = np.empty((0, *_empty_extra_shape(raw, extra_keys)), dtype=object)
    elif int(flat_sel[-1]) - int(flat_sel[0]) + 1 == len(flat_sel) and (
        len(flat_sel) == 1 or bool(np.all(np.diff(flat_sel) == 1))
    ):
        sub_flat = raw[(slice(int(flat_sel[0]), int(flat_sel[-1]) + 1), *extra_keys)]
    else:
        sub_flat = raw.to_array()[(flat_sel, *extra_keys)]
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
    pending_errors: Mapping[int, Any] | None = None,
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
            pending_errors=pending_errors,
        )
    return _slice_multi_parent_ragged(
        raw,
        logical_key,
        split.parent_keys,
        split.extra_keys,
        in_layout,
        rem_extra=split.rem_extra,
        rem_logical=split.rem_logical,
        pending_errors=pending_errors,
    )


def _build_ragged_error_context(
    func: PipeFunc,
    selected_kwargs: dict[str, Any],
    kwargs: dict[str, Any],
    error_handling: Literal["raise", "continue"],
    map_error_info: dict[str, ErrorInfo] | None,
) -> ErrorContext:
    if error_handling == "raise":
        if callable(func.resources):  # type: ignore[has-type]
            kw_for_resources = kwargs if func.resources_scope == "map" else selected_kwargs
            selected_kwargs[_EVALUATED_RESOURCES] = func.resources(kw_for_resources)  # type: ignore[has-type]
        return _CTX_RAISE
    _res, error_infos = _prepare_execution_environment(
        func,
        selected_kwargs,
        kwargs,
        error_handling,
        map_error_info,
    )
    return ErrorContext(mode=error_handling, error_info=error_infos.element)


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


def _dump_regular_producer_output(
    reg_arr: StorageBase,
    parent_key: tuple[int, ...],
    val: Any,
    *,
    return_results: bool,
) -> Any:
    if not reg_arr.dump_in_subprocess:
        return val
    reg_arr.dump(parent_key, val)
    if return_results:
        return val
    if _is_error_snapshot(val):
        return ErrorStub(is_propagated=isinstance(val, PropagatedErrorSnapshot))
    return _InternalShape(_try_shape(val))


def _call_and_validate_ragged_producer(
    func: PipeFunc,
    ms: MapSpec,
    selected_kwargs: dict[str, Any],
    *,
    cache: _CacheBase | None,
    ctx: ErrorContext,
    error_handling: Literal["raise", "continue"],
) -> tuple[dict[str, tuple[list[Any], bool]], dict[str, Any]]:
    cache_key = (
        None
        if cache is None
        else (func._cache_id, "ragged_producer", error_handling, to_hashable(selected_kwargs))
    )
    if cache is not None and cache_key in cache:
        cached = cache.get(cache_key)
        assert isinstance(cached, _CachedRaggedOutputs)
        ragged_rows = {
            name: (list(items), is_err) for name, (items, is_err) in cached.ragged_rows.items()
        }
        return ragged_rows, dict(cached.raw_regular)

    t_start = time.monotonic() if isinstance(cache, HybridCache) else 0.0
    output = (
        create_propagated_error(ctx.error_info, func, selected_kwargs)
        if ctx.mode == "continue" and ctx.error_info
        else _call_user(func, selected_kwargs, ctx)
    )
    output_names = at_least_tuple(func.output_name)
    ragged_set = set(ms.ragged_output_names)
    picked = _pick_output(func, output, error_handling)
    ragged_rows = {}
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
    if cache is not None:
        cached_val = _CachedRaggedOutputs(
            ragged_rows={
                name: (list(items), is_err) for name, (items, is_err) in ragged_rows.items()
            },
            raw_regular=dict(raw_regular),
        )
        if isinstance(cache, HybridCache):
            cache.put(cache_key, cached_val, time.monotonic() - t_start)
        else:
            cache.put(cache_key, cached_val)
    return ragged_rows, raw_regular


def _run_ragged_producer_iteration(
    parent_idx: int,
    *,
    func: PipeFunc,
    kwargs: dict[str, Any],
    select_plan: _RaggedSelectionPlan,
    regular_arrays: dict[str, StorageBase],
    staging_dir: Path | None,
    cache: _CacheBase | None = None,
    error_handling: Literal["raise", "continue"] = "raise",
    map_error_info: dict[str, ErrorInfo] | None = None,
    return_results: bool = True,
) -> tuple[Any, ...]:
    assert func.mapspec is not None
    ms = func.mapspec
    selected_kwargs = select_plan.select(func, kwargs, parent_idx)
    ctx = _build_ragged_error_context(func, selected_kwargs, kwargs, error_handling, map_error_info)
    ragged_rows, raw_regular = _call_and_validate_ragged_producer(
        func,
        ms,
        selected_kwargs,
        cache=cache,
        ctx=ctx,
        error_handling=error_handling,
    )
    output_names = at_least_tuple(func.output_name)
    ragged_set = set(ms.ragged_output_names)
    parent_key = _shape_to_key(select_plan.external_shape, parent_idx)
    regular_vals = {
        name: _dump_regular_producer_output(
            regular_arrays[name],
            parent_key,
            val,
            return_results=return_results,
        )
        for name, val in raw_regular.items()
    }

    result_entries: list[Any] = []
    for name in output_names:
        if name not in ragged_set:
            result_entries.append(regular_vals[name])
            continue
        items, is_err = ragged_rows[name]
        if staging_dir is not None:
            stage_ragged_row(staging_dir, name, parent_idx, items)
            result_entries.append(_RaggedLength(length=len(items), is_error=is_err))
        else:
            result_entries.append(_RaggedRowResult(items=items, is_error=is_err))
    return tuple(result_entries)


def _check_persisted_producer_coverage(
    ms: MapSpec,
    run_info: RunInfo,
    active_parents: list[int],
) -> None:
    for name in ms.ragged_output_names:
        if name not in run_info.ragged_layouts:
            continue
        persisted = run_info.ragged_layouts[name]
        if not persisted.covers_parents(active_parents):
            computed_set = set(persisted.computed_parents or ())
            uncomputed = [p for p in active_parents if p not in computed_set]
            msg = (
                f"Cannot resume ragged output '{name}' with expanded `fixed_indices`:"
                f" previously computed parent indices {persisted.computed_parents},"
                f" but this run requests uncomputed parent index(es) {uncomputed}."
                " Re-run with `resume=False` or use a fresh `run_folder`."
            )
            raise ValueError(msg)


def _validate_recomputed_producer_layout_pre(
    ms: MapSpec,
    run_info: RunInfo,
    active_parents: list[int],
    parent_shape: tuple[int, ...],
) -> None:
    """Fail fast before recomputing a producer if narrowed ``fixed_indices`` would shift CSR offsets."""
    active_set = set(active_parents)
    for name in ms.ragged_output_names:
        prior_layout = run_info.ragged_layouts.get(name)
        if prior_layout is None:
            continue
        if prior_layout.parent_shape != parent_shape:
            msg = (
                f"Cannot resume ragged producer output '{name}': parent shape"
                f" {parent_shape} does not match persisted parent shape"
                f" {prior_layout.parent_shape}."
            )
            raise ValueError(msg)
        prior_computed = (
            range(prior_layout.n_parents)
            if prior_layout.computed_parents is None
            else prior_layout.computed_parents
        )
        dropped_nonzero = [
            p
            for p in prior_computed
            if p not in active_set
            and int(prior_layout.offsets[p + 1] - prior_layout.offsets[p]) > 0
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

    _check_persisted_producer_coverage(ms, run_info, active_parents)

    arrays: list[StorageBase] = [store[name] for name in at_least_tuple(func.output_name)]  # type: ignore[misc]
    ragged_arrays: list[StorageBase] = [store[name] for name in ms.ragged_output_names]  # type: ignore[misc]
    regular_arrays: dict[str, StorageBase] = {
        name: store[name]  # type: ignore[misc]
        for name in ms.regular_output_names
    }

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
            all(regular_arrays[name].has_index(p) for p in active_parents)
            for name in ms.regular_output_names
        )
        already_complete = layouts_ok and regular_ok

    if not already_complete:
        _validate_recomputed_producer_layout_pre(ms, run_info, active_parents, parent_shape)

    staging_dir = (
        ragged_staging_dir(run_info.run_folder, ms.ragged_output_names)
        if not already_complete
        and run_info.run_folder is not None
        and not return_results
        and all(arr.dump_in_subprocess for arr in ragged_arrays)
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
            if (
                staging_dir is not None
                and all(
                    _staging_file(staging_dir, name, p).is_file() for name in ms.ragged_output_names
                )
                and all(regular_arrays[name].has_index(p) for name in ms.regular_output_names)
            ):
                existing.append(p)
            else:
                missing.append(p)

    _update_status_if_needed(status, existing, missing)
    map_error_info = (
        _scan_ragged_map_error_info(kwargs, run_info)
        if _should_scan_map_error_info(func, run_info.error_handling)
        else None
    )
    in_ragged_layouts, in_ragged_meta, in_pending = _input_ragged_context(ms, run_info)
    select_plan = _RaggedSelectionPlan(
        mode="producer",
        mapspec=ms,
        in_ragged_layouts=in_ragged_layouts,
        in_ragged_meta=in_ragged_meta,
        external_axes=parent_axes,
        external_shape=parent_shape,
        in_pending_errors=in_pending,
    )
    process_index = functools.partial(
        _run_ragged_producer_iteration,
        func=func,
        kwargs=kwargs,
        select_plan=select_plan,
        regular_arrays=regular_arrays,
        staging_dir=staging_dir,
        cache=cache,
        error_handling=run_info.error_handling,
        map_error_info=map_error_info,
        return_results=return_results,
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
    output_names: tuple[str, ...],
    args: _MapSpecArgs,
    state: _RaggedProducerState,
    outputs_list: list[list[Any]],
) -> tuple[RaggedLayout, dict[str, dict[int, list[Any]]], dict[str, dict[int, Any]]]:
    n_parents = prod(state.parent_shape)
    ragged_set = set(ms.ragged_output_names)
    lengths = [0] * n_parents
    error_parents: list[int] = []
    rows_by_output: dict[str, dict[int, list[Any]]] = {n: {} for n in ms.ragged_output_names}
    reg_by_output: dict[str, dict[int, Any]] = {n: {} for n in ms.regular_output_names}

    for p in args.existing:
        assert state.staging_dir is not None
        items = load_staged_ragged_row(state.staging_dir, ms.ragged_output_names[0], p)
        lengths[p] = len(items)
        if len(items) == 1 and _is_error_snapshot(items[0]):
            error_parents.append(p)

    primary_pos = output_names.index(ms._primary_output.name)
    for p, row_tuple in zip(args.missing, outputs_list):
        primary_entry = row_tuple[primary_pos]
        if isinstance(primary_entry, _RaggedLength):
            lengths[p] = primary_entry.length
            is_err = primary_entry.is_error
        else:
            assert isinstance(primary_entry, _RaggedRowResult)
            lengths[p] = len(primary_entry.items)
            is_err = primary_entry.is_error
        if is_err:
            error_parents.append(p)
        for name, entry in zip(output_names, row_tuple):
            if name in ragged_set:
                if isinstance(entry, _RaggedRowResult):
                    rows_by_output[name][p] = entry.items
            else:
                reg_by_output[name][p] = entry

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


def _materialize_ragged_producer_outputs(
    ms: MapSpec,
    store: dict[str, StoreType],
    state: _RaggedProducerState,
    layout: RaggedLayout,
    rows_by_output: dict[str, dict[int, list[Any]]],
    *,
    run_info: RunInfo,
    return_results: bool,
) -> dict[str, RaggedArray]:
    ragged_results: dict[str, RaggedArray] = {}
    for name in ms.ragged_output_names:
        _update_shape_in_store((layout.total,), (True,), store, name)
        arr = store[name]
        assert isinstance(arr, StorageBase)
        flat_result = np.empty(layout.total, dtype=object) if return_results else None
        for p in state.active_parents:
            if state.staging_dir is not None:
                items = load_staged_ragged_row(state.staging_dir, name, p)
            else:
                items = rows_by_output[name][p]
            start = int(layout.offsets[p])
            for j, elem in enumerate(items):
                flat_idx = start + j
                arr.dump((flat_idx,), elem)
                if flat_result is not None:
                    flat_result[flat_idx] = elem
        if flat_result is not None:
            meta = run_info.ragged_meta[name]
            ragged_results[name] = RaggedArray(
                flat_result,
                layout,
                logical_axes=meta.logical_axes,
                extra_axes=meta.extra_axes,
            )
    return ragged_results


def _materialize_regular_producer_outputs(
    ms: MapSpec,
    store: dict[str, StoreType],
    args: _MapSpecArgs,
    state: _RaggedProducerState,
    reg_by_output: dict[str, dict[int, Any]],
    *,
    return_results: bool,
) -> dict[str, np.ndarray]:
    n_parents = prod(state.parent_shape)
    regular_results: dict[str, np.ndarray] = {}
    for name in ms.regular_output_names:
        arr = store[name]
        assert isinstance(arr, StorageBase)
        reg_result = np.empty(n_parents, dtype=object) if return_results else None
        for p in args.missing:
            val = reg_by_output[name][p]
            if not arr.dump_in_subprocess:
                arr.dump(_shape_to_key(state.parent_shape, p), val)
            if reg_result is not None:
                reg_result[p] = val
        if reg_result is not None:
            for p in args.existing:
                reg_result[p] = arr.get_from_index(p)
            regular_results[name] = reg_result.reshape(state.parent_shape)
    return regular_results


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
    outputs_list: list[list[Any]],
    run_info: RunInfo,
    return_results: bool,
) -> tuple[Any, ...] | None:
    assert func.mapspec is not None
    ms = func.mapspec
    output_names = at_least_tuple(func.output_name)
    ragged_set = set(ms.ragged_output_names)

    if state.already_complete:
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
        output_names,
        args,
        state,
        outputs_list,
    )
    try:
        layout = _validate_recomputed_producer_layout_post(ms, run_info, layout)
    except ValueError:
        _cleanup_staging_dir(state.staging_dir)
        raise
    ragged_results = _materialize_ragged_producer_outputs(
        ms,
        store,
        state,
        layout,
        rows_by_output,
        run_info=run_info,
        return_results=return_results,
    )
    regular_results = _materialize_regular_producer_outputs(
        ms,
        store,
        args,
        state,
        reg_by_output,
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
    return tuple(
        ragged_results[name] if name in ragged_set else regular_results[name]
        for name in output_names
    )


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
) -> tuple[bool, bool]:
    if not array.full_shape_is_resolved():
        return False, False
    dump_val: Any = np.full(array.resolved_internal_shape, output, dtype=object)
    should_dump = (
        array.dump_in_subprocess
        if not in_post_process
        else (not array.dump_in_subprocess or not array.has_index(index))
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
    ctx = _build_ragged_error_context(func, selected_kwargs, kwargs, error_handling, map_error_info)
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
            output_names,
            arrays,
            fixed_mask,
            run_info.pending_ragged_errors,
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
    in_ragged_layouts, in_ragged_meta, in_pending = _input_ragged_context(ms, run_info)
    select_plan = _RaggedSelectionPlan(
        mode="consumer",
        mapspec=ms,
        in_ragged_layouts=in_ragged_layouts,
        in_ragged_meta=in_ragged_meta,
        external_axes=(),
        external_shape=resolved_ext_shape,
        out_layout=out_layout,
        extra_external_axes=primary_meta.extra_external_axes,
        in_pending_errors=in_pending,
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
    output_names: tuple[str, ...],
    arrays: Sequence[StorageBase],
    fixed_mask: np.flatiter[npt.NDArray[np.bool_]] | None,
    pending_ragged_errors: Mapping[str, Mapping[int, Any]],
) -> tuple[list[int], list[int]]:
    masks: list[list[bool]] = []
    for name, arr in zip(output_names, arrays):
        if arr.full_shape_is_resolved():
            masks.append(arr.mask_linear())
        else:
            n_ext = prod(arr.resolved_shape)
            pending = pending_ragged_errors.get(name, {})
            masks.append([i not in pending for i in range(n_ext)])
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


def _flush_pending_ragged_errors(
    arr: StorageBase,
    pending: Mapping[int, Any],
) -> None:
    """Flush previously unresolved error snapshots into a now-resolved storage array."""
    ext_shape = arr.resolved_shape
    int_shape = arr.resolved_internal_shape
    for ext_idx, err in pending.items():
        ext_key = _shape_to_key(ext_shape, ext_idx)
        dump_val = np.full(int_shape, err, dtype=object) if int_shape else err
        arr.dump(ext_key, dump_val)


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
) -> tuple[RaggedArray | None, bool]:
    flushed = False
    if pending := run_info.pending_ragged_errors.get(name):
        _flush_pending_ragged_errors(arr, pending)
        flushed = True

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
        return (
            RaggedArray(
                res_arr.reshape(arr_full_shape),
                state.layout,
                logical_axes=meta.logical_axes,
                extra_axes=meta.extra_axes,
            ),
            flushed,
        )
    return None, flushed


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
                else read_ragged_storage_flat(arr, pending_errors=None, masked=False)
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
    flushed_pending_names: list[str] = []
    result_objects: list[RaggedArray] = []
    selected_set = set(args.missing) | set(args.existing)

    for out_i, (name, arr) in enumerate(zip(output_names, arrays)):
        _try_resolve_consumer_array_shape(arr, out_i, outputs_list, args.existing)
        if arr.full_shape_is_resolved():
            ra, flushed = _finalize_resolved_ragged_consumer_output(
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
            if flushed:
                flushed_pending_names.append(name)
            full_shapes[name] = arr.full_shape
            if ra is not None:
                result_objects.append(ra)
        else:
            new_errors = {
                index: outputs[out_i] for index, outputs in zip(args.missing, outputs_list)
            }
            assert all(_is_error_snapshot(v) for v in new_errors.values())
            run_info.update_pending_ragged_errors(name, new_errors)
            full_shapes[name] = (*state.flat_external_shape, *arr.internal_shape)
            if return_results:
                all_pending = run_info.pending_ragged_errors.get(name, {})
                selected_pending = {i: all_pending[i] for i in selected_set if i in all_pending}
                meta = run_info.ragged_meta[name]
                result_objects.append(
                    read_ragged_storage_array(
                        arr,
                        state.layout,
                        logical_axes=meta.logical_axes,
                        extra_axes=meta.extra_axes,
                        pending_errors=selected_pending,
                        masked=False,
                    ),
                )

    run_info.register_ragged_layout(
        output_names,
        state.layout,
        store,
        full_shapes=full_shapes,
    )
    for name in flushed_pending_names:
        run_info.clear_pending_ragged_errors(name)

    if not return_results:
        return None
    return tuple(result_objects)


# ---------------------------------------------------------------------------
# Ragged reducer execution (regular MapSpec slicing ragged inputs)
# ---------------------------------------------------------------------------


def _run_ragged_reducer_iteration(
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
    force_dump: bool = False,
) -> tuple[Any, ...]:
    selected_kwargs = select_plan.select(func, kwargs, index)
    ctx = _build_ragged_error_context(func, selected_kwargs, kwargs, error_handling, map_error_info)
    output = _get_or_set_cache(func, selected_kwargs, cache, ctx, error_handling)
    outputs = _pick_output(func, output, error_handling)
    has_dumped = _update_array(
        func,
        arrays,
        shape,
        shape_mask,
        index,
        outputs,
        in_post_process=False,
        force_dump=force_dump,
    )
    if has_dumped and not return_results:
        return _InternalShape.from_outputs(outputs)
    return outputs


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
    assert shape_is_resolved(external_shape)
    external_axes = tuple(ax for ax, m in zip(ms.output_indices, mask) if m)

    arrays: list[StorageBase] = [store[name] for name in at_least_tuple(func.output_name)]  # type: ignore[misc]
    result_arrays = _init_result_arrays(func.output_name, shape, return_results)
    map_error_info = (
        _scan_ragged_map_error_info(kwargs, run_info)
        if _should_scan_map_error_info(func, run_info.error_handling)
        else None
    )
    in_ragged_layouts, in_ragged_meta, in_pending = _input_ragged_context(ms, run_info)
    select_plan = _RaggedSelectionPlan(
        mode="reducer",
        mapspec=ms,
        in_ragged_layouts=in_ragged_layouts,
        in_ragged_meta=in_ragged_meta,
        external_axes=external_axes,
        external_shape=external_shape,
        in_pending_errors=in_pending,
    )
    process_index = functools.partial(
        _run_ragged_reducer_iteration,
        func=func,
        kwargs=kwargs,
        select_plan=select_plan,
        shape=shape,
        shape_mask=mask,
        arrays=arrays,
        cache=cache,
        error_handling=run_info.error_handling,
        map_error_info=map_error_info,
        return_results=return_results,
    )
    fixed_mask = _mask_fixed_axes(fixed_indices, ms, shape, mask)
    existing, missing = _existing_and_missing_indices(arrays, fixed_mask)  # type: ignore[arg-type]
    _update_status_if_needed(status, existing, missing)
    return _MapSpecArgs(process_index, existing, missing, result_arrays, mask, arrays)
