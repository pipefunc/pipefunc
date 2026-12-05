"""Provides `xarray` integration for `pipefunc`."""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from pipefunc._utils import infer_shape, pandas_to_polars, requires

from ._load import _load_output_from_store, maybe_load_data
from ._mapspec import (
    MapSpec,
    RaggedArrayMeta,
    _mapspec_axes_positional,
    analyze_ragged_mapspecs,
    trace_dependencies,
)
from ._ragged import RaggedArray, RaggedLayout
from ._run_info import RunInfo
from ._shapes import _coerce_root_ragged_input, extract_root_ragged_inputs, has_ragged_activity

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from collections.abc import Set as AbstractSet
    from pathlib import Path
    from typing import Any, Literal

    from pipefunc import Pipeline

    from ._result import ResultDict

_RAGGED_DOMAINS_ATTR = "_pipefunc_ragged_domains"
_REGULAR_POS_ATTR = "_pipefunc_regular_pos_coords"
_RAGGED_ORIG_DIMS_ATTR = "_pipefunc_orig_dims"
_POS_COORD_PREFIX = "__pipefunc_pos_"
_MISSING = object()
_AxisKey = tuple[str, int]


@dataclass
class DimensionlessArray:
    """A class to represent an array without dimensions."""

    arr: np.ndarray


@dataclass
class _RaggedDomain:
    """Positional domain descriptor for one distinct ragged CSR layout."""

    dim_name: str
    parent_axes: tuple[str, ...]
    ragged_axis: str
    parent_shape: tuple[int, ...]
    parent_positions: tuple[np.ndarray, ...]
    ragged_positions: np.ndarray
    ragged_level: str = ""
    pos_coord_name: str = ""
    coord_names: set[str] = field(default_factory=set)
    parent_coords: dict[str, tuple[tuple[str, ...], np.ndarray, bool]] = field(default_factory=dict)

    @property
    def suffix(self) -> str:
        _, sep, tail = self.dim_name.partition("#")
        return f"{sep}{tail}" if sep else ""


def _unique_name(base: str, taken: set[str], suffix: str = "", *, prefer_base: bool = False) -> str:
    if prefer_base and base not in taken:
        taken.add(base)
        return base
    candidate, n = f"{base}{suffix}", 2
    while candidate in taken:
        candidate, n = f"{base}{suffix}_{n}", n + 1
    taken.add(candidate)
    return candidate


class _RaggedDomainRegistry:
    """Assigns deterministic composite dimensions and coord names per distinct CSR layout."""

    def __init__(self, reserved_dims: set[str] | None = None) -> None:
        self._by_key: dict[tuple[Any, ...], _RaggedDomain] = {}
        self._used_dims: set[str] = set(reserved_dims or ())
        self._used_coords: set[str] = set()

    def get_or_create(self, layout: RaggedLayout) -> _RaggedDomain:
        key = (
            layout.parent_axes,
            layout.parent_shape,
            layout.ragged_axis,
            layout.offsets.tobytes(),
            layout.error_parents,
            layout.computed_parents,
        )
        if key in self._by_key:
            return self._by_key[key]
        base = f"{':'.join(layout.parent_axes)}:{layout.ragged_axis}*"
        dim_name, suffix, n = base, "", 2
        while dim_name in self._used_dims:
            suffix, n = f"#{n}", n + 1
            dim_name = f"{base}{suffix}"
        self._used_dims.add(dim_name)
        if layout.total == 0:
            empty = np.empty(0, dtype=np.int64)
            p_pos, r_pos = tuple(empty.copy() for _ in layout.parent_axes), empty
        else:
            pf = layout.parent_indices
            p_pos = tuple(
                np.asarray(a, dtype=np.int64) for a in np.unravel_index(pf, layout.parent_shape)
            )
            r_pos = np.arange(layout.total, dtype=np.int64) - layout.offsets[pf]
        p_axes, r_ax, p_shape = layout.parent_axes, layout.ragged_axis, layout.parent_shape
        r_lvl = f"{r_ax}{suffix}"
        taken = self._used_dims | self._used_coords
        pos_coord = _unique_name(f"{_POS_COORD_PREFIX}r{len(self._by_key)}", taken)
        self._used_coords.add(pos_coord)
        domain = _RaggedDomain(dim_name, p_axes, r_ax, p_shape, p_pos, r_pos, r_lvl, pos_coord)
        self._by_key[key] = domain
        return domain

    def register_coord(self, domain: _RaggedDomain, base_name: str, ragged_level: str) -> str:
        if base_name in domain.coord_names:
            return base_name
        coord_name, n = base_name, 2
        if coord_name in self._used_coords:
            coord_name = f"{base_name}{domain.suffix or '#2'}"
            while coord_name in self._used_coords:
                n += 1
                coord_name = f"{base_name}#{n}"
        self._used_coords.add(coord_name)
        if not domain.coord_names:
            domain.ragged_level = ragged_level
        domain.coord_names.add(coord_name)
        return coord_name


@dataclass
class _XarrayContext:
    inputs: dict[str, Any]
    data_loader: Callable[[str], Any]
    load_intermediate: bool
    ragged_meta: dict[str, RaggedArrayMeta]
    all_dependencies: dict[str, dict[str, tuple[str, ...]]]
    axes_mapping: dict[str, tuple[str | None, ...]]
    domain_registry: _RaggedDomainRegistry
    produced_names: AbstractSet[str]


def _build_context(
    mapspecs: list[MapSpec],
    inputs: dict[str, Any],
    data_loader: Callable[[str], Any],
    *,
    load_intermediate: bool,
    defaults: Mapping[str, Any] | None = None,
    produced_names: AbstractSet[str] | None = None,
) -> _XarrayContext:
    produced = set(produced_names or ()) | {o.name for ms in mapspecs for o in ms.outputs}
    ragged_meta: dict[str, RaggedArrayMeta] = {}
    effective_inputs = inputs
    if has_ragged_activity(mapspecs, inputs, defaults):
        root_names = (set(inputs) | (set(defaults) if defaults else set())) - produced
        root_ragged = extract_root_ragged_inputs(root_names, inputs, defaults)
        ragged_meta = analyze_ragged_mapspecs(
            mapspecs,
            produced_names=produced,
            root_ragged_inputs=root_ragged,
        )
        if defaults:
            missing_ragged_defaults = {
                name: defaults[name]
                for name in ragged_meta
                if name not in inputs and name in defaults and name not in produced
            }
            if missing_ragged_defaults:
                effective_inputs = {**inputs, **missing_ragged_defaults}
    axes_map = _mapspec_axes_positional(mapspecs)
    reg = _RaggedDomainRegistry(
        {ax for axes in axes_map.values() for ax in axes if ax is not None} | produced,
    )
    deps = trace_dependencies(mapspecs)
    return _XarrayContext(
        effective_inputs,
        data_loader,
        load_intermediate,
        ragged_meta,
        deps,
        axes_map,
        reg,
        produced,
    )


def _make_run_folder_loader(run_info: RunInfo) -> Callable[[str], Any]:
    store, cache = run_info.init_store(), {}

    def _load(output_name: str) -> Any:
        if output_name not in cache:
            cache[output_name] = _load_output_from_store(output_name, run_info, store)
        return cache[output_name]

    return _load


def load_xarray(
    output_name: str,
    mapspecs: list[MapSpec],
    inputs: dict[str, Any],
    run_folder: str | Path,
    *,
    load_intermediate: bool = True,
) -> xr.DataArray:
    """Load and represent the data as an `xarray.DataArray`."""
    run_info = RunInfo.load(run_folder)
    loader = _make_run_folder_loader(run_info)
    ctx = _build_context(
        mapspecs,
        inputs,
        loader,
        load_intermediate=load_intermediate,
        defaults=run_info.defaults,
        produced_names=run_info.all_output_names,
    )
    return _xarray(output_name, ctx)


def load_xarray_dataset(
    mapspecs: list[MapSpec],
    inputs: dict[str, Any],
    *,
    run_folder: str | Path,
    output_names: list[str] | None = None,
    load_intermediate: bool = True,
    _run_info: RunInfo | None = None,
) -> xr.Dataset:
    """Load the xarray dataset."""
    run_info = _run_info if _run_info is not None else RunInfo.load(run_folder)
    return _xarray_dataset(
        mapspecs,
        inputs,
        data_loader=_make_run_folder_loader(run_info),
        output_names=output_names or sorted(run_info.all_output_names),
        load_intermediate=load_intermediate,
        defaults=run_info.defaults,
        produced_names=run_info.all_output_names,
    )


def xarray_dataset_from_results(
    inputs: dict[str, Any],
    results: ResultDict,
    pipeline: Pipeline,
    *,
    load_intermediate: bool = True,
) -> xr.Dataset:
    """Load the xarray dataset from the results as returned by `pipefunc.Pipeline.map`."""
    return _xarray_dataset(
        pipeline.mapspecs(),
        inputs,
        data_loader=lambda name: results[name].output,
        output_names=sorted(results.keys()),
        load_intermediate=load_intermediate,
        defaults=pipeline.defaults,
        produced_names=pipeline.all_output_names,
    )


def _maybe_to_array(x: Any) -> np.ndarray | Any:
    if isinstance(x, (np.ndarray, RaggedArray)):
        return x
    shape = infer_shape(x)
    if shape == ():
        return x
    arr = np.empty(shape, dtype=object)
    arr[:] = x
    return arr


def _reshape_if_needed(array: Any, n_dims: int) -> Any:
    if not isinstance(array, np.ndarray) or n_dims <= 0 or array.ndim <= n_dims:
        return array
    expected = array.shape[:n_dims]
    out = np.empty(expected, dtype=object)
    for idx in np.ndindex(expected):
        out[idx] = array[idx]
    return out


def _load_dep_array(name: str, axes: tuple[str, ...], ctx: _XarrayContext) -> Any:
    if name in ctx.inputs:
        array = maybe_load_data(ctx.inputs[name])
    elif ctx.load_intermediate:
        array = ctx.data_loader(name)
    else:
        return _MISSING
    return _reshape_if_needed(_maybe_to_array(array), len(axes))


def _build_coords_from_mapping(
    coord_mapping: dict[tuple[str, ...], dict[str, list[Any]]],
) -> dict[str, tuple[tuple[str, ...], Any]]:
    coords: dict[str, tuple[tuple[str, ...], Any]] = {}
    for axes, dct in coord_mapping.items():
        if len(dct) == 1:
            name, (array,) = next(iter(dct.items()))
        else:
            names, arrays = list(dct.keys()), list(itertools.chain.from_iterable(dct.values()))
            name, first = ":".join(names), arrays[0]
            if isinstance(first, np.ndarray) and first.ndim > 1:
                array = np.empty(first.shape, dtype=object)
                for i in np.ndindex(first.shape):
                    array[i] = tuple(arr[i] for arr in arrays)
            else:
                array = _create_multiindex(arrays, names=names)
        coords[name] = (axes, array)
    return coords


def _build_ragged_parent_coord(
    domain: _RaggedDomain,
    registry: _RaggedDomainRegistry,
    parent_deps: list[tuple[str, tuple[str, ...], np.ndarray]],
) -> tuple[str, pd.MultiIndex]:
    axis_pos = {ax: idx for idx, ax in enumerate(domain.parent_axes)}
    by_pos: dict[int, list[tuple[str, tuple[str, ...], np.ndarray]]] = defaultdict(list)
    for item in parent_deps:
        by_pos[min(axis_pos[ax] for ax in item[1])].append(item)

    names: list[str] = []
    arrays: list[Any] = []
    covered: set[str] = set()
    for p_pos, p_ax in enumerate(domain.parent_axes):
        for dep_name, dep_axes, dep_arr in sorted(by_pos.get(p_pos, ())):
            idx = tuple(domain.parent_positions[axis_pos[ax]] for ax in dep_axes)
            names.append(dep_name)
            arrays.append(dep_arr[idx])
            domain.parent_coords[dep_name] = (dep_axes, dep_arr, False)
            covered.update(dep_axes)
        if p_ax not in covered:
            names.append(p_ax)
            arrays.append(domain.parent_positions[p_pos])
            p_arr = np.arange(domain.parent_shape[p_pos], dtype=np.int64)
            domain.parent_coords[p_ax] = ((p_ax,), p_arr, True)

    base_r = f"{domain.ragged_axis}{domain.suffix}"
    r_name = base_r if base_r not in names else f"{domain.ragged_axis}*{domain.suffix}"
    r_name = f"{r_name}_idx" if r_name in names else r_name
    names.append(r_name)
    arrays.append(domain.ragged_positions)
    coord_name = registry.register_coord(domain, ":".join(names), r_name)
    return coord_name, _create_multiindex(arrays, names=names)


def _expand_mixed_dep(
    array: np.ndarray,
    dep_axes: tuple[str, ...],
    domain: _RaggedDomain,
) -> tuple[tuple[str, ...], np.ndarray]:
    p_set = set(domain.parent_axes)
    p_axes = [ax for ax in dep_axes if ax in p_set]
    e_axes = [ax for ax in dep_axes if ax not in p_set]
    transposed = np.transpose(array, [dep_axes.index(ax) for ax in (*p_axes, *e_axes)])
    p_idx = tuple(domain.parent_positions[domain.parent_axes.index(ax)] for ax in p_axes)
    return (domain.dim_name, *e_axes), transposed[p_idx + (slice(None),) * len(e_axes)]


def _axes_match(
    dep_axes: tuple[str, ...],
    mapped_axes: tuple[str | None, ...] | None,
) -> bool:
    if mapped_axes is None or len(dep_axes) > len(mapped_axes):
        return False
    return mapped_axes[: len(dep_axes)] == dep_axes and all(
        a is None for a in mapped_axes[len(dep_axes) :]
    )


def _xarray_ragged(output_name: str, data: RaggedArray, ctx: _XarrayContext) -> xr.DataArray:
    domain = ctx.domain_registry.get_or_create(data.layout)
    parent_set, extra_set = set(domain.parent_axes), set(data.extra_axes)
    parent_deps: list[tuple[str, tuple[str, ...], np.ndarray]] = []
    extra_map: dict[tuple[str, ...], dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
    extra_named: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}

    for name, axes in ctx.all_dependencies.get(output_name, {}).items():
        if not _axes_match(axes, ctx.axes_mapping.get(name)):
            continue
        if name in ctx.ragged_meta:
            if name in ctx.inputs:
                val = maybe_load_data(ctx.inputs[name])
                ra = (
                    val
                    if isinstance(val, RaggedArray)
                    else _coerce_root_ragged_input(val, ctx.ragged_meta[name])
                )
                if ra.layout == data.layout and set(ra.extra_axes) <= extra_set:
                    r_dims = (domain.dim_name, *ra.extra_axes)
                    extra_named[name] = (r_dims, _reshape_if_needed(ra.flat_data, len(r_dims)))
            continue
        if (array := _load_dep_array(name, axes, ctx)) is _MISSING:
            continue
        arr_nd = array if isinstance(array, np.ndarray) else np.asarray(array)
        axes_set = set(axes)
        if axes_set <= parent_set:
            parent_deps.append((name, axes, arr_nd))
        elif axes_set <= extra_set:
            extra_map[axes][name].append(array)
        elif axes_set <= (parent_set | extra_set):
            extra_named[name] = _expand_mixed_dep(arr_nd, axes, domain)

    p_coord, p_mi = _build_ragged_parent_coord(domain, ctx.domain_registry, parent_deps)
    coords: dict[str, tuple[tuple[str, ...], Any]] = {
        p_coord: ((domain.dim_name,), p_mi),
        domain.pos_coord_name: ((domain.dim_name,), np.arange(data.total, dtype=np.int64)),
        **extra_named,
        **_build_coords_from_mapping(extra_map),
    }
    dims = (domain.dim_name, *data.extra_axes)
    flat = _reshape_if_needed(data.flat_data, len(dims))
    da = xr.DataArray(flat, coords=coords, dims=dims, name=output_name)
    da.attrs[_RAGGED_DOMAINS_ATTR] = {domain.dim_name: domain}
    da.attrs[_RAGGED_ORIG_DIMS_ATTR] = dims
    for c in da.coords:
        da.coords[c].attrs[_RAGGED_ORIG_DIMS_ATTR] = tuple(str(d) for d in da.coords[c].dims)
    return da


def _xarray(output_name: str, ctx: _XarrayContext) -> xr.DataArray:
    data = ctx.data_loader(output_name)
    if isinstance(data, RaggedArray):
        return _xarray_ragged(output_name, data, ctx)
    coord_map: dict[tuple[str, ...], dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
    ragged_dep_axes: set[str] = set()
    for name, axes in ctx.all_dependencies.get(output_name, {}).items():
        if name in ctx.ragged_meta:
            ragged_dep_axes.update(axes)
            continue
        if not _axes_match(axes, ctx.axes_mapping.get(name)):
            continue
        if (array := _load_dep_array(name, axes, ctx)) is not _MISSING:
            if isinstance(array, RaggedArray):
                ragged_dep_axes.update(axes)
                continue
            coord_map[axes][name].append(array)
    out_dims = tuple(ax for ax in ctx.axes_mapping[output_name] if ax is not None)
    reshaped = _reshape_if_needed(_maybe_to_array(data), len(out_dims))
    coords = _build_coords_from_mapping(coord_map)
    if ragged_dep_axes:
        covered_dims = {ax for coord_axes, _ in coords.values() for ax in coord_axes}
        arr_shape = np.shape(reshaped)
        for dim_idx, dim in enumerate(out_dims):
            if dim in ragged_dep_axes and dim not in covered_dims and dim_idx < len(arr_shape):
                coord_name = (
                    _unique_name(dim, set(ctx.produced_names) | set(coords), "_idx")
                    if dim in ctx.produced_names or dim in coords
                    else dim
                )
                coords[coord_name] = ((dim,), np.arange(arr_shape[dim_idx], dtype=np.int64))
    return xr.DataArray(reshaped, coords=coords, dims=out_dims, name=output_name)


def _xarray_dataset(
    mapspecs: list[MapSpec],
    inputs: dict[str, Any],
    *,
    data_loader: Callable[[str], Any],
    output_names: list[str],
    load_intermediate: bool = True,
    defaults: Mapping[str, Any] | None = None,
    produced_names: AbstractSet[str] | None = None,
) -> xr.Dataset:
    ctx = _build_context(
        mapspecs,
        inputs,
        data_loader,
        load_intermediate=load_intermediate,
        defaults=defaults,
        produced_names=produced_names,
    )
    mapspec_outputs = [n for ms in mapspecs for n in ms.output_names if n in output_names]
    single_outputs = [n for n in output_names if n not in mapspec_outputs]
    data_arrays = {name: _xarray(name, ctx) for name in mapspec_outputs}
    all_coords = {coord for da in data_arrays.values() for coord in da.coords}
    to_merge = [v for k, v in data_arrays.items() if k not in all_coords]

    ragged_domains: dict[str, _RaggedDomain] = {}
    for da in to_merge:
        ragged_domains.update(da.attrs.get(_RAGGED_DOMAINS_ATTR, {}))
    ds = xr.merge(to_merge, compat="override")
    ds.attrs.pop(_RAGGED_ORIG_DIMS_ATTR, None)
    if ragged_domains:
        ds.attrs[_RAGGED_DOMAINS_ATTR] = ragged_domains
        taken = (
            {str(c) for c in ds.coords} | {str(v) for v in ds.data_vars} | {str(d) for d in ds.dims}
        )
        reg_pos_coords: dict[str, tuple[str, int]] = {}
        reg_assign: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
        for dim in ds.dims:
            dim_str = str(dim)
            if dim_str in ragged_domains:
                continue
            orig_size = int(ds.sizes[dim_str])
            pos_name = _unique_name(f"{_POS_COORD_PREFIX}d_{dim_str}", taken)
            reg_pos_coords[dim_str] = (pos_name, orig_size)
            reg_assign[pos_name] = ((dim_str,), np.arange(orig_size, dtype=np.int64))
        if reg_assign:
            ds = ds.assign_coords(reg_assign)
            ds.attrs[_REGULAR_POS_ATTR] = reg_pos_coords
    else:
        ds.attrs.pop(_RAGGED_DOMAINS_ATTR, None)

    for name in single_outputs:
        array = _maybe_to_array(data_loader(name))
        if isinstance(array, np.ndarray):
            ds[name] = ((), DimensionlessArray(array))
        else:
            scalar = np.empty((), dtype=object)
            scalar[()] = array
            ds[name] = ((), scalar)

    if ragged_domains:
        for var in ds.variables.values():
            var.attrs[_RAGGED_ORIG_DIMS_ATTR] = tuple(str(d) for d in var.dims)
    return ds


def _raw_ragged_domains(ds: xr.Dataset) -> dict[Any, Any]:
    raw: dict[Any, Any] = {}
    if isinstance(ds_raw := ds.attrs.get(_RAGGED_DOMAINS_ATTR), dict):
        raw.update(ds_raw)
    for var in ds.data_vars.values():
        if isinstance(var_raw := var.attrs.get(_RAGGED_DOMAINS_ATTR), dict):
            raw.update(var_raw)
    return raw


def _get_ragged_domains(ds: xr.Dataset) -> dict[str, _RaggedDomain]:
    domains: dict[str, _RaggedDomain] = {}
    for d, dom in _raw_ragged_domains(ds).items():
        if not isinstance(dom, _RaggedDomain):
            continue
        live_dim = str(d)
        if dom.pos_coord_name and dom.pos_coord_name in ds.coords:
            pos_dims = ds.coords[dom.pos_coord_name].dims
            if len(pos_dims) == 1:
                live_dim = str(pos_dims[0])
        if live_dim in ds.dims or (bool(dom.pos_coord_name) and dom.pos_coord_name in ds.coords):
            domains[live_dim] = replace(dom, dim_name=live_dim) if live_dim != dom.dim_name else dom
    return domains


def _get_regular_pos_coords(ds: xr.Dataset) -> dict[str, tuple[str, int]]:
    raw = ds.attrs.get(_REGULAR_POS_ATTR)
    if not isinstance(raw, dict):
        return {}
    result: dict[str, tuple[str, int]] = {}
    for d, info in raw.items():
        if isinstance(info, tuple) and len(info) == len(("name", 0)):
            pos_name, orig_size = info
            result[str(d)] = (str(pos_name), int(orig_size))
    return result


def _internal_pos_coord_names(ds: xr.Dataset) -> set[str]:
    names: set[str] = set()
    for dom in _raw_ragged_domains(ds).values():
        if isinstance(dom, _RaggedDomain) and dom.pos_coord_name:
            names.add(dom.pos_coord_name)
    for pos_name, _orig_size in _get_regular_pos_coords(ds).values():
        names.add(pos_name)
    return names


def _split_tuple_columns(
    df: pd.DataFrame,
    *,
    tuple_cols: list[str] | None = None,
    protected: set[str] | None = None,
) -> pd.DataFrame:
    result_df = df.copy()
    cols = [c for c in df.columns if ":" in c] if tuple_cols is None else tuple_cols
    taken = set(protected or ()) | set(result_df.columns)
    for col in cols:
        if col not in result_df.columns:
            continue
        for i, new_col in enumerate(col.split(":")):
            need_disambig = protected is not None and new_col in protected
            target = _unique_name(new_col, taken, "_coord") if need_disambig else new_col
            taken.add(target)
            result_df[target] = (
                pd.Series(dtype=object) if len(df) == 0 else df[col].apply(lambda x, i=i: x[i])
            )
        result_df = result_df.drop(col, axis=1)
    return result_df


def _unwrap_scalar_value(val: Any) -> Any:
    if isinstance(val, np.ndarray) and val.ndim == 0:
        val = val.item()
    return val.arr if isinstance(val, DimensionlessArray) else val


_ParentLookupEntry = tuple[tuple[_AxisKey, ...], np.ndarray, tuple[np.ndarray | None, ...] | None]


@dataclass
class _DfExportState:
    domains: dict[str, _RaggedDomain]
    all_data_vars: set[str]
    used_names: set[str]
    ragged_cols: dict[str, str]
    parent_lookup: dict[str, _ParentLookupEntry]
    regular_pos_coords: dict[str, tuple[str, int]] = field(default_factory=dict)
    internal_pos_coords: set[str] = field(default_factory=set)
    dim_to_pos_col: dict[_AxisKey, str] = field(default_factory=dict)
    internal_cols: set[str] = field(default_factory=set)

    def alloc_pos_col(self, axis_key: _AxisKey) -> str:
        if axis_key not in self.dim_to_pos_col:
            dim, size = axis_key
            col = _unique_name(f"__pf_pos_{dim}_{size}__", self.used_names)
            self.dim_to_pos_col[axis_key] = col
            self.internal_cols.add(col)
        return self.dim_to_pos_col[axis_key]


def _regular_dim_axis_and_indices(
    ds: xr.Dataset,
    dim_str: str,
    regular_pos_coords: Mapping[str, tuple[str, int]],
) -> tuple[_AxisKey, np.ndarray]:
    reg_info = regular_pos_coords.get(dim_str)
    if (
        reg_info is not None
        and reg_info[0] in ds.coords
        and ds.coords[reg_info[0]].dims == (dim_str,)
    ):
        pos_name, orig_size = reg_info
        return (dim_str, orig_size), np.asarray(ds.coords[pos_name].data, dtype=np.int64)
    size = int(ds.sizes[dim_str])
    return (dim_str, size), np.arange(size, dtype=np.int64)


def _regular_dim_pos_and_remap(
    ds: xr.Dataset,
    dim_str: str,
    regular_pos_coords: Mapping[str, tuple[str, int]],
) -> tuple[_AxisKey, np.ndarray | None]:
    axis_key, orig_indices = _regular_dim_axis_and_indices(ds, dim_str, regular_pos_coords)
    orig_size = axis_key[1]
    if len(orig_indices) == orig_size and np.array_equal(
        orig_indices,
        np.arange(orig_size, dtype=np.int64),
    ):
        return axis_key, None
    remap = np.full(orig_size, -1, dtype=np.int64)
    remap[orig_indices] = np.arange(len(orig_indices), dtype=np.int64)
    return axis_key, remap


def _iter_regular_user_coords(
    ds: xr.Dataset,
    domains: Mapping[str, _RaggedDomain],
    internal_pos_coords: set[str],
) -> list[tuple[str, xr.DataArray]]:
    return [
        (c_str, coord_var)
        for c_name, coord_var in ds.coords.items()
        if (c_str := str(c_name)) not in internal_pos_coords
        and ":" not in c_str
        and not any(str(d) in domains for d in coord_var.dims)
    ]


def _regular_coord_entries(
    ds: xr.Dataset,
    regular_coords: list[tuple[str, xr.DataArray]],
    regular_pos_coords: Mapping[str, tuple[str, int]],
) -> dict[str, _ParentLookupEntry]:
    entries: dict[str, _ParentLookupEntry] = {}
    for c_str, coord_var in regular_coords:
        keys_and_remaps = [
            _regular_dim_pos_and_remap(ds, str(d), regular_pos_coords) for d in coord_var.dims
        ]
        axis_keys = tuple(ak for ak, _ in keys_and_remaps)
        remaps = tuple(rm for _, rm in keys_and_remaps)
        remaps_opt = remaps if any(rm is not None for rm in remaps) else None
        entries[c_str] = (axis_keys, np.asarray(coord_var.data), remaps_opt)
    return entries


def _resolve_parent_col(
    ds: xr.Dataset,
    name: str,
    axes: tuple[str, ...],
    axis_keys: tuple[_AxisKey, ...],
    *,
    is_synth: bool,
    all_data_vars: set[str],
    regular_entries: Mapping[str, _ParentLookupEntry],
    reserved: set[str],
    fallback_cols: dict[_AxisKey, str],
) -> str:
    if is_synth:
        assert len(axis_keys) == 1
        synth_key = axis_keys[0]
        if synth_key not in fallback_cols:
            if (
                name not in all_data_vars
                and name in regular_entries
                and regular_entries[name][0] == axis_keys
            ):
                fallback_cols[synth_key] = name
            else:
                fallback_cols[synth_key] = _unique_name(name, reserved, "_idx", prefer_base=True)
        return fallback_cols[synth_key]
    if name in all_data_vars and tuple(str(d) for d in ds[name].dims) != axes:
        return _unique_name(name, reserved, "_coord")
    return name


def _resolve_domain_columns(
    ds: xr.Dataset,
    domains: dict[str, _RaggedDomain],
    all_data_vars: set[str],
    internal_pos_coords: set[str],
    regular_pos_coords: Mapping[str, tuple[str, int]],
) -> tuple[dict[str, str], dict[str, _ParentLookupEntry]]:
    regular_coords = _iter_regular_user_coords(ds, domains, internal_pos_coords)
    regular_entries = _regular_coord_entries(ds, regular_coords, regular_pos_coords)
    reserved = set(all_data_vars) | set(regular_entries)
    for dom in domains.values():
        reserved.update(k for k, (_, _, is_synth) in dom.parent_coords.items() if not is_synth)
    ragged_cols: dict[str, str] = {}
    parent_lookup: dict[str, _ParentLookupEntry] = {}
    fallback_cols: dict[_AxisKey, str] = {}

    for dim in ds.dims:
        dom_opt = domains.get(str(dim))
        if dom_opt is None:
            continue
        r_lvl = dom_opt.ragged_level
        ragged_cols[dom_opt.dim_name] = _unique_name(r_lvl, reserved, "_idx", prefer_base=True)
        size_by_axis = dict(zip(dom_opt.parent_axes, dom_opt.parent_shape))
        for name, (axes, arr, is_synth) in dom_opt.parent_coords.items():
            axis_keys = tuple((ax, size_by_axis[ax]) for ax in axes)
            col = _resolve_parent_col(
                ds,
                name,
                axes,
                axis_keys,
                is_synth=is_synth,
                all_data_vars=all_data_vars,
                regular_entries=regular_entries,
                reserved=reserved,
                fallback_cols=fallback_cols,
            )
            parent_lookup.setdefault(col, (axis_keys, arr, None))

    for c_str, entry in regular_entries.items():
        parent_lookup.setdefault(c_str, entry)
    return ragged_cols, parent_lookup


def _collect_frame_pos_coords(
    sub_ds: xr.Dataset,
    state: _DfExportState,
) -> tuple[
    dict[str, tuple[tuple[str, ...], np.ndarray]],
    dict[_AxisKey, str],
    dict[str, str],
    set[str],
]:
    pos_coords: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    frame_pos: dict[_AxisKey, str] = {}
    ragged_pos_cols: dict[str, str] = {}
    resolvable_ragged: set[str] = set()
    for idx, dim in enumerate(sub_ds.dims):
        dim_str = str(dim)
        if dim_str in state.domains:
            dom = state.domains[dim_str]
            col = _unique_name(f"__pf_rpos_{idx}__", state.used_names)
            ragged_pos_cols[dim_str] = col
            if dom.pos_coord_name in sub_ds.coords and sub_ds.coords[dom.pos_coord_name].dims == (
                dim_str,
            ):
                orig_r_pos = np.asarray(sub_ds.coords[dom.pos_coord_name].data, dtype=np.int64)
                resolvable_ragged.add(dim_str)
            else:
                orig_r_pos = np.arange(sub_ds.sizes[dim_str], dtype=np.int64)
                if len(dom.ragged_positions) == sub_ds.sizes[dim_str]:
                    resolvable_ragged.add(dim_str)
            pos_coords[col] = ((dim_str,), orig_r_pos)
            continue
        axis_key, orig_reg_pos = _regular_dim_axis_and_indices(
            sub_ds,
            dim_str,
            state.regular_pos_coords,
        )
        col = state.alloc_pos_col(axis_key)
        frame_pos[axis_key] = col
        pos_coords[col] = ((dim_str,), orig_reg_pos)
    return pos_coords, frame_pos, ragged_pos_cols, resolvable_ragged


def _sub_dataset_to_frame(
    sub_ds: xr.Dataset,
    state: _DfExportState,
) -> tuple[pd.DataFrame, dict[_AxisKey, str]]:
    pos_coords, frame_pos, ragged_pos_cols, resolvable_ragged = _collect_frame_pos_coords(
        sub_ds,
        state,
    )

    drop = [c for c in sub_ds.coords if not (set(sub_ds.coords[c].dims) <= set(sub_ds.dims))]
    drop.extend(c for c in state.internal_pos_coords if c in sub_ds.coords)
    for d in resolvable_ragged:
        dom = state.domains[d]
        drop.extend(c for c in dom.coord_names if c in sub_ds.coords)
    if drop:
        sub_ds = sub_ds.drop_vars(list(dict.fromkeys(drop)))

    df = sub_ds.assign_coords(pos_coords).to_dataframe()
    if idx_coords := [n for n in df.index.names if n in sub_ds.coords]:
        df = df.reset_index(level=idx_coords)
    df = df.reset_index(drop=True)
    if tuple_cols := [str(c) for c in sub_ds.coords if ":" in str(c) and str(c) in df.columns]:
        df = _split_tuple_columns(df, tuple_cols=tuple_cols, protected=state.all_data_vars)

    for ragged_dim, r_pos_col in ragged_pos_cols.items():
        dom = state.domains[ragged_dim]
        r_pos = df[r_pos_col].to_numpy(dtype=np.int64)
        if ragged_dim in resolvable_ragged:
            empty = np.empty(0, dtype=np.int64)
            df[state.ragged_cols[ragged_dim]] = dom.ragged_positions[r_pos] if len(r_pos) else empty
            for p_ax, p_size, p_idx in zip(dom.parent_axes, dom.parent_shape, dom.parent_positions):
                axis_key = (p_ax, p_size)
                p_col = state.alloc_pos_col(axis_key)
                df[p_col] = p_idx[r_pos] if len(r_pos) else empty
                frame_pos[axis_key] = p_col
        df = df.drop(columns=[r_pos_col])
    return df, frame_pos


def _merge_normalized_frames(
    frames: list[tuple[pd.DataFrame, dict[_AxisKey, str]]],
    state: _DfExportState,
) -> tuple[pd.DataFrame, dict[_AxisKey, str]]:
    merged_df, merged_pos = frames[0]
    for next_df, next_pos in frames[1:]:
        shared = sorted(set(merged_pos) & set(next_pos))
        if shared:
            join_cols = [merged_pos[d] for d in shared]
            overlap = [c for c in next_df if c in merged_df and c not in state.internal_cols]
            rename_r = {c: _unique_name(f"__pf_r_{c}__", state.used_names) for c in overlap}
            right = next_df.rename(columns=rename_r)
            merged_df = merged_df.merge(right, on=join_cols, how="outer")
            for col, r_col in rename_r.items():
                merged_df[col] = merged_df[col].where(merged_df[col].notna(), merged_df[r_col])
                merged_df = merged_df.drop(columns=[r_col])
        else:
            merged_df = merged_df.merge(next_df, how="cross")
        merged_pos = {**merged_pos, **next_pos}
    return merged_df, merged_pos


def _remap_parent_indices(
    valid: np.ndarray,
    idx_arrays: list[np.ndarray],
    remaps: tuple[np.ndarray | None, ...],
) -> tuple[np.ndarray, list[np.ndarray]]:
    remapped: list[np.ndarray] = []
    in_slice = np.ones(len(idx_arrays[0]), dtype=bool)
    for raw_idx, rmap in zip(idx_arrays, remaps):
        if rmap is None:
            remapped.append(raw_idx)
        else:
            mapped = rmap[raw_idx]
            in_slice &= mapped >= 0
            remapped.append(mapped)
    new_valid = np.zeros(len(valid), dtype=bool)
    if not in_slice.any():
        return new_valid, []
    new_valid[np.flatnonzero(valid)[in_slice]] = True
    return new_valid, [a[in_slice] for a in remapped]


def _apply_parent_coords(
    df: pd.DataFrame,
    dim_pos_map: dict[_AxisKey, str],
    state: _DfExportState,
) -> pd.DataFrame:
    for col, (axis_keys, arr, remaps) in state.parent_lookup.items():
        if col in state.all_data_vars and col in df.columns:
            continue
        if len(df) == 0:
            if col not in df.columns:
                df[col] = pd.Series(dtype=arr.dtype)
            continue
        if not axis_keys or not all(ak in dim_pos_map for ak in axis_keys):
            continue
        pos_s = [df[dim_pos_map[ak]] for ak in axis_keys]
        valid = np.all([s.notna().to_numpy() for s in pos_s], axis=0)
        if not valid.any():
            continue
        idx_arrays = [s.to_numpy()[valid].astype(np.int64) for s in pos_s]
        if remaps is not None:
            valid, idx_arrays = _remap_parent_indices(valid, idx_arrays, remaps)
            if not valid.any():
                continue
        if valid.all():
            out = arr[tuple(idx_arrays)]
        else:
            vals = arr[tuple(idx_arrays)]
            dtype: Any = (
                np.result_type(vals.dtype, np.float64) if vals.dtype.kind in "iuf" else object
            )
            out = np.full(len(df), np.nan, dtype=dtype)
            out[valid] = vals
        df[col] = pd.Series(list(out), index=df.index) if out.dtype == object else out
    return df


def _partition_dataset_vars(
    ds: xr.Dataset,
    domains: dict[str, _RaggedDomain],
) -> tuple[list[str], list[list[str]]]:
    scalar_vars: list[str] = []
    regular_vars: list[str] = []
    ragged_groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for var_name in ds.data_vars:
        name = str(var_name)
        var_dims = tuple(str(d) for d in ds[name].dims)
        if not var_dims:
            scalar_vars.append(name)
        elif var_ragged := tuple(d for d in var_dims if d in domains):
            ragged_groups[var_ragged].append(name)
        else:
            regular_vars.append(name)
    reg = [regular_vars] if regular_vars else []
    return scalar_vars, reg + [ragged_groups[k] for k in sorted(ragged_groups)]


def _recorded_orig_dims(
    var: xr.DataArray,
    fallback: tuple[str, ...] | None = None,
) -> tuple[str, ...] | None:
    raw = var.attrs.get(_RAGGED_ORIG_DIMS_ATTR)
    if isinstance(raw, (tuple, list)):
        return tuple(str(d) for d in raw)
    return fallback


def _expand_collapsed_var(
    var: xr.DataArray,
    recorded_dims: tuple[str, ...] | None,
    collapsed: set[str],
) -> xr.Variable:
    if not recorded_dims:
        return var.variable
    cur_dims = tuple(str(d) for d in var.dims)
    missing = [d for d in recorded_dims if d in collapsed and d not in cur_dims]
    if not missing:
        return var.variable
    missing_set = set(missing)
    new_dims = tuple(d for d in recorded_dims if d in cur_dims or d in missing_set) + tuple(
        d for d in cur_dims if d not in recorded_dims
    )
    cur_ordered = tuple(d for d in new_dims if d not in missing_set)
    data = var.transpose(*cur_ordered).data if cur_ordered != cur_dims else var.data
    insert_axes = tuple(i for i, d in enumerate(new_dims) if d in missing_set)
    return xr.Variable(new_dims, np.expand_dims(data, axis=insert_axes), attrs=var.attrs)


def _normalize_collapsed_dims(
    ds: xr.Dataset,
    domains: Mapping[str, _RaggedDomain],
    regular_pos_coords: Mapping[str, tuple[str, int]],
) -> xr.Dataset:
    collapsed: set[str] = set()
    pos_fallback: dict[str, tuple[str, ...]] = {}
    for d, dom in domains.items():
        if dom.pos_coord_name:
            pos_fallback[dom.pos_coord_name] = (d,)
            if (
                d not in ds.dims
                and dom.pos_coord_name in ds.coords
                and ds.coords[dom.pos_coord_name].dims == ()
            ):
                collapsed.add(d)
    for d, (pos_name, _orig_size) in regular_pos_coords.items():
        pos_fallback[pos_name] = (d,)
        if d not in ds.dims and pos_name in ds.coords and ds.coords[pos_name].dims == ():
            collapsed.add(d)
    if not collapsed:
        return ds

    new_data_vars = {
        str(name): _expand_collapsed_var(var, _recorded_orig_dims(var), collapsed)
        for name, var in ds.data_vars.items()
    }
    new_coords = {
        str(name): _expand_collapsed_var(
            var,
            _recorded_orig_dims(var, pos_fallback.get(str(name))),
            collapsed,
        )
        for name, var in ds.coords.items()
    }
    return xr.Dataset(new_data_vars, coords=new_coords, attrs=ds.attrs)


def _ragged_dataset_to_dataframe(ds: xr.Dataset, domains: dict[str, _RaggedDomain]) -> pd.DataFrame:
    regular_pos_coords = _get_regular_pos_coords(ds)
    ds = _normalize_collapsed_dims(ds, domains, regular_pos_coords)
    all_data_vars = {str(v) for v in ds.data_vars}
    internal_pos_coords = _internal_pos_coord_names(ds)
    used_names: set[str] = (
        set(all_data_vars)
        | {str(c) for c in ds.coords}
        | {str(d) for d in ds.dims}
        | {part for c in ds.coords if ":" in str(c) for part in str(c).split(":")}
    )
    ragged_cols, parent_lookup = _resolve_domain_columns(
        ds,
        domains,
        all_data_vars,
        internal_pos_coords,
        regular_pos_coords,
    )
    state = _DfExportState(
        domains,
        all_data_vars,
        used_names,
        ragged_cols,
        parent_lookup,
        regular_pos_coords=regular_pos_coords,
        internal_pos_coords=internal_pos_coords,
    )
    scalar_vars, groups = _partition_dataset_vars(ds, domains)
    if not groups:
        return pd.DataFrame({n: [_unwrap_scalar_value(ds[n].data)] for n in scalar_vars})

    frames = [_sub_dataset_to_frame(ds[g], state) for g in groups]
    df, pos = _merge_normalized_frames(frames, state)
    df = _apply_parent_coords(df, pos, state)
    if drop_cols := [c for c in df.columns if c in state.internal_cols]:
        df = df.drop(columns=drop_cols)
    n_rows = len(df)
    for name in scalar_vars:
        val = _unwrap_scalar_value(ds[name].data)
        need_obj = n_rows == 0 or isinstance(val, (np.ndarray, RaggedArray))
        df[name] = pd.Series([val] * n_rows, dtype=object) if need_obj else [val] * n_rows
    return df.reset_index(drop=True)


def xarray_dataset_to_dataframe(ds: xr.Dataset) -> pd.DataFrame:
    """Convert an xarray dataset to a pandas dataframe.

    When ragged positional domains are present alongside parent-level variables,
    variables are normalized per domain and combined via an outer relational
    join on exact parent axis positions so parent-level rows without ragged
    entries are preserved without taking a Cartesian product.
    """
    if domains := _get_ragged_domains(ds):
        return _ragged_dataset_to_dataframe(ds, domains)
    if drop_internal := [c for c in _internal_pos_coord_names(ds) if c in ds.coords]:
        ds = ds.drop_vars(drop_internal)
    if not ds.coords:
        return pd.DataFrame({k: [_unwrap_scalar_value(v.data)] for k, v in ds.data_vars.items()})
    if not ds.dims:
        row = {
            **{str(k): [_unwrap_scalar_value(v.data)] for k, v in ds.coords.items()},
            **{str(k): [_unwrap_scalar_value(v.data)] for k, v in ds.data_vars.items()},
        }
        return _split_tuple_columns(pd.DataFrame(row))
    df = ds.to_dataframe().reset_index(drop=True)
    if len(df) > 0:
        for col in df.columns:
            if isinstance(df[col].iloc[0], DimensionlessArray):
                df[col] = df[col].apply(lambda x: x.arr)
    return _split_tuple_columns(df)


def _is_obj_na(v: Any) -> bool:
    return v is pd.NA or (isinstance(v, (float, np.floating)) and bool(np.isnan(v)))


def _ragged_pandas_to_polars(df: pd.DataFrame) -> Any:
    requires("polars", reason="pandas_to_polars conversion", extras="polars")
    import polars as pl

    try:
        return pl.from_pandas(df)
    except ImportError:
        cols = []
        for col in df.columns:
            s = df[col]
            if isinstance(s.dtype, pd.api.extensions.ExtensionDtype):
                na_none: Any = None
                vals = s.to_numpy(dtype=object, na_value=na_none).tolist()
                dtype = pl.String if isinstance(s.dtype, pd.StringDtype) else None
                cols.append(pl.Series(col, vals, dtype=dtype))
            elif s.dtype == object:
                raw = s.to_numpy()
                cleaned = np.empty(len(raw), dtype=object)
                cleaned[:] = [None if _is_obj_na(v) else v for v in raw]
                try:
                    cols.append(pl.Series(col, cleaned))
                except TypeError:
                    cols.append(pl.Series(col, cleaned.tolist(), dtype=pl.Object))
            else:
                arr = s.to_numpy()
                cols.append(
                    pl.Series(
                        col,
                        arr,
                        nan_to_null=bool(np.issubdtype(arr.dtype, np.floating)),
                    ),
                )
        return pl.DataFrame(cols)


def _dataset_to_dataframe(
    ds: xr.Dataset,
    *,
    backend: Literal["pandas", "polars"] = "pandas",
) -> Any:
    df = xarray_dataset_to_dataframe(ds)
    if backend == "pandas":
        return df
    if backend == "polars":
        return _ragged_pandas_to_polars(df) if _get_ragged_domains(ds) else pandas_to_polars(df)
    msg = f"Unknown backend '{backend}'. Expected 'pandas' or 'polars'."  # pragma: no cover
    raise ValueError(msg)  # pragma: no cover


def _create_multiindex(arrays: list[Any], *, names: list[str]) -> pd.MultiIndex:
    """Create a pandas MultiIndex, with a fallback for unhashable types."""
    try:
        return pd.MultiIndex.from_arrays(arrays, names=names)
    except TypeError:
        codes = [range(len(arr)) for arr in arrays]
        levels = [pd.Index(arr) for arr in arrays]
        return pd.MultiIndex(levels=levels, codes=codes, names=names, verify_integrity=False)
