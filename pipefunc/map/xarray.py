"""Provides `xarray` integration for `pipefunc`."""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from pipefunc._utils import infer_shape

from ._load import load_outputs, maybe_load_data
from ._mapspec import (
    MapSpec,
    RaggedArrayMeta,
    analyze_ragged_mapspecs,
    mapspec_axes,
    trace_dependencies,
)
from ._ragged import RaggedArray, RaggedLayout
from ._run_info import RunInfo
from ._shapes import _coerce_root_ragged_input, extract_root_ragged_inputs, has_ragged_activity

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Any

    from pipefunc import Pipeline

    from ._result import ResultDict

_RAGGED_PARENT_INDICES_ATTR = "_pipefunc_ragged_parent_indices"
_POS_COL_PREFIX = "__pipefunc_pos__"
_RAGGED_POS_PREFIX = "__pipefunc_ragged_pos__"


def load_xarray(
    output_name: str,
    mapspecs: list[MapSpec],
    inputs: dict[str, Any],
    run_folder: str | Path,
    *,
    load_intermediate: bool = True,
) -> xr.DataArray:
    """Load and represent the data as an `xarray.DataArray`."""
    return _xarray(
        output_name,
        mapspecs,
        inputs,
        data_loader=partial(_data_loader, run_folder=run_folder),  # type: ignore[arg-type]
        load_intermediate=load_intermediate,
    )


def load_xarray_dataset(
    mapspecs: list[MapSpec],
    inputs: dict[str, Any],
    *,
    run_folder: str | Path,
    output_names: list[str] | None = None,
    load_intermediate: bool = True,
) -> xr.Dataset:
    """Load the xarray dataset."""
    if not output_names:
        run_info = RunInfo.load(run_folder)
        output_names = sorted(run_info.all_output_names)
    return _xarray_dataset(
        mapspecs,
        inputs,
        data_loader=partial(_data_loader, run_folder=run_folder),  # type: ignore[arg-type]
        output_names=output_names,
        load_intermediate=load_intermediate,
    )


def xarray_dataset_from_results(
    inputs: dict[str, Any],
    results: ResultDict,
    pipeline: Pipeline,
    *,
    load_intermediate: bool = True,
) -> xr.Dataset:
    """Load the xarray dataset from the results as returned by `pipefunc.Pipeline.map`."""
    mapspecs = pipeline.mapspecs()
    output_names = sorted(results.keys())
    return _xarray_dataset(
        mapspecs,
        inputs,
        data_loader=partial(_data_loader, data=results),
        output_names=output_names,
        load_intermediate=load_intermediate,
    )


def _data_loader(
    output_name: str,
    *,
    run_folder: Path | None = None,
    data: ResultDict | None = None,
) -> Any:
    if data is not None:
        assert data is not None
        return data[output_name].output
    assert run_folder is not None
    return load_outputs(output_name, run_folder=run_folder)


def _ragged_dim_name(parent_axes: tuple[str, ...], ragged_axis: str) -> str:
    return f"{':'.join(parent_axes)}:{ragged_axis}*"


def _parse_ragged_dim(dim: str) -> tuple[tuple[str, ...], str] | None:
    if not dim.endswith("*") or ":" not in dim:
        return None
    parts = dim[:-1].split(":")
    min_parts = 2
    if len(parts) < min_parts:
        return None
    return tuple(parts[:-1]), parts[-1]


def _build_coords_from_mapping(
    coord_mapping: dict[tuple[str, ...], dict[str, list[Any]]],
) -> dict[str, tuple[tuple[str, ...], Any]]:
    coords: dict[str, tuple[tuple[str, ...], Any]] = {}
    for axes, dct in coord_mapping.items():
        if len(dct) == 1:
            name, (array,) = next(iter(dct.items()))
        else:
            names = list(dct.keys())
            name = ":".join(names)
            arrays = list(itertools.chain.from_iterable(dct.values()))
            first = arrays[0]
            if isinstance(first, np.ndarray) and first.ndim > 1:  # not supported in pandas
                shape = first.shape
                array = np.empty(shape, dtype=object)
                for i in np.ndindex(shape):
                    array[i] = tuple(arr[i] for arr in arrays)
            else:
                array = _create_multiindex(arrays, names=names)
        coords[name] = (axes, array)
    return coords


def _load_ragged_input(raw_value: Any, meta: RaggedArrayMeta) -> RaggedArray:
    loaded = maybe_load_data(raw_value)
    if isinstance(loaded, RaggedArray):
        return loaded
    return _coerce_root_ragged_input(loaded, meta)


def _reshape_ragged_flat(flat_data: np.ndarray, n_dims: int) -> np.ndarray:
    if flat_data.ndim <= n_dims:
        return flat_data
    expected_shape = flat_data.shape[:n_dims]
    new_array = np.empty(expected_shape, dtype=object)
    for index in np.ndindex(expected_shape):
        new_array[index] = flat_data[index]
    return new_array


def _unravel_ragged_indices(
    layout: RaggedLayout,
) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    if layout.total == 0:
        unraveled = tuple(np.empty(0, dtype=np.int64) for _ in layout.parent_axes)
        return unraveled, np.empty(0, dtype=np.int64)
    parent_flat = layout.parent_indices
    unraveled = tuple(
        np.asarray(arr, dtype=np.int64)
        for arr in np.unravel_index(parent_flat, layout.parent_shape)
    )
    ragged_idx = np.arange(layout.total, dtype=np.int64) - layout.offsets[parent_flat]
    return unraveled, ragged_idx


def _build_ragged_parent_coord(
    layout: RaggedLayout,
    parent_deps: list[tuple[str, tuple[str, ...], np.ndarray]],
    unraveled_parents: tuple[np.ndarray, ...],
    ragged_idx: np.ndarray,
) -> tuple[str, pd.MultiIndex]:
    axis_to_pos = {ax: idx for idx, ax in enumerate(layout.parent_axes)}
    deps_by_first_pos: dict[int, list[tuple[str, tuple[str, ...], np.ndarray]]] = defaultdict(list)
    for dep_name, dep_axes, dep_array in parent_deps:
        first_pos = min(axis_to_pos[ax] for ax in dep_axes)
        deps_by_first_pos[first_pos].append((dep_name, dep_axes, dep_array))

    coord_names: list[str] = []
    coord_arrays: list[Any] = []
    covered_axes: set[str] = set()
    for p_pos, p_ax in enumerate(layout.parent_axes):
        for dep_name, dep_axes, dep_array in sorted(
            deps_by_first_pos.get(p_pos, ()),
            key=lambda item: item[0],
        ):
            idx = tuple(unraveled_parents[axis_to_pos[ax]] for ax in dep_axes)
            coord_names.append(dep_name)
            coord_arrays.append(dep_array[idx])
            covered_axes.update(dep_axes)
        if p_ax not in covered_axes:
            coord_names.append(p_ax)
            coord_arrays.append(unraveled_parents[p_pos])

    ragged_name = (
        layout.ragged_axis if layout.ragged_axis not in coord_names else f"{layout.ragged_axis}*"
    )
    coord_names.append(ragged_name)
    coord_arrays.append(ragged_idx)
    return ":".join(coord_names), _create_multiindex(coord_arrays, names=coord_names)


def _expand_mixed_parent_extra_dep(
    array: np.ndarray,
    dep_axes: tuple[str, ...],
    layout: RaggedLayout,
    unraveled_parents: tuple[np.ndarray, ...],
    ragged_dim: str,
) -> tuple[tuple[str, ...], np.ndarray]:
    parent_axes_set = set(layout.parent_axes)
    parent_dep_axes = [ax for ax in dep_axes if ax in parent_axes_set]
    extra_dep_axes = [ax for ax in dep_axes if ax not in parent_axes_set]
    perm = [dep_axes.index(ax) for ax in (*parent_dep_axes, *extra_dep_axes)]
    transposed = np.transpose(array, perm)
    idx_tuple = tuple(unraveled_parents[layout.parent_axes.index(ax)] for ax in parent_dep_axes) + (
        slice(None),
    ) * len(extra_dep_axes)
    expanded = transposed[idx_tuple]
    return (ragged_dim, *extra_dep_axes), expanded


def _xarray_ragged(
    output_name: str,
    data: RaggedArray,
    mapspecs: list[MapSpec],
    inputs: dict[str, Any],
    data_loader: Callable[[str], Any],
    *,
    load_intermediate: bool,
    ragged_meta: dict[str, RaggedArrayMeta],
) -> xr.DataArray:
    all_dependencies = trace_dependencies(mapspecs)
    target_dependencies = all_dependencies.get(output_name, {})
    axes_mapping = mapspec_axes(mapspecs)

    layout = data.layout
    ragged_dim = _ragged_dim_name(layout.parent_axes, layout.ragged_axis)
    parent_axes_set = set(layout.parent_axes)
    extra_axes_set = set(data.extra_axes)
    unraveled_parents, ragged_idx = _unravel_ragged_indices(layout)

    parent_deps: list[tuple[str, tuple[str, ...], np.ndarray]] = []
    extra_coord_mapping: dict[tuple[str, ...], dict[str, list[Any]]] = defaultdict(
        lambda: defaultdict(list),
    )
    extra_named_coords: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}

    for name, axes in target_dependencies.items():
        if axes != axes_mapping.get(name):
            continue
        if name in ragged_meta:
            if name not in inputs:
                continue
            root_ra = _load_ragged_input(inputs[name], ragged_meta[name])
            if (
                root_ra.layout.parent_axes == layout.parent_axes
                and root_ra.layout.ragged_axis == layout.ragged_axis
                and root_ra.layout.total == layout.total
                and set(root_ra.extra_axes) <= extra_axes_set
            ):
                root_dims = (ragged_dim, *root_ra.extra_axes)
                extra_named_coords[name] = (
                    root_dims,
                    _reshape_ragged_flat(root_ra.flat_data, len(root_dims)),
                )
            continue

        if name in inputs:
            array = maybe_load_data(inputs[name])
        elif load_intermediate:
            array = data_loader(name)
        else:
            continue

        array = _maybe_to_array(array)
        array = _reshape_if_needed(array, name, axes_mapping)
        arr_nd = array if isinstance(array, np.ndarray) else np.asarray(array)
        axes_set = set(axes)
        if axes_set <= parent_axes_set:
            parent_deps.append((name, axes, arr_nd))
        elif axes_set <= extra_axes_set:
            extra_coord_mapping[axes][name].append(array)
        elif axes_set <= (parent_axes_set | extra_axes_set):
            extra_named_coords[name] = _expand_mixed_parent_extra_dep(
                arr_nd,
                axes,
                layout,
                unraveled_parents,
                ragged_dim,
            )

    coords: dict[str, tuple[tuple[str, ...], Any]] = {}
    parent_coord_name, parent_mi = _build_ragged_parent_coord(
        layout,
        parent_deps,
        unraveled_parents,
        ragged_idx,
    )
    coords[parent_coord_name] = ((ragged_dim,), parent_mi)
    coords.update(extra_named_coords)
    coords.update(_build_coords_from_mapping(extra_coord_mapping))

    dims = (ragged_dim, *data.extra_axes)
    flat = _reshape_ragged_flat(data.flat_data, len(dims))
    da = xr.DataArray(flat, coords=coords, dims=dims, name=output_name)
    da.attrs[_RAGGED_PARENT_INDICES_ATTR] = {
        ragged_dim: dict(zip(layout.parent_axes, unraveled_parents)),
    }
    return da


def _ragged_meta_for_xarray(
    mapspecs: list[MapSpec],
    inputs: dict[str, Any],
) -> dict[str, RaggedArrayMeta]:
    if not has_ragged_activity(mapspecs, inputs):
        return {}
    root_ragged = extract_root_ragged_inputs(inputs, inputs)
    return analyze_ragged_mapspecs(mapspecs, root_ragged_inputs=root_ragged)


def _xarray(
    output_name: str,
    mapspecs: list[MapSpec],
    inputs: dict[str, Any],
    data_loader: Callable[[str], Any],
    *,
    load_intermediate: bool = True,
    ragged_meta: dict[str, RaggedArrayMeta] | None = None,
) -> xr.DataArray:
    """Load and represent the data as an `xarray.DataArray`."""
    if ragged_meta is None:
        ragged_meta = _ragged_meta_for_xarray(mapspecs, inputs)
    data = data_loader(output_name)
    if isinstance(data, RaggedArray):
        return _xarray_ragged(
            output_name,
            data,
            mapspecs,
            inputs,
            data_loader,
            load_intermediate=load_intermediate,
            ragged_meta=ragged_meta,
        )

    all_dependencies = trace_dependencies(mapspecs)
    target_dependencies = all_dependencies.get(output_name, {})
    axes_mapping = mapspec_axes(mapspecs)
    coord_mapping: dict[tuple[str, ...], dict[str, list[Any]]] = defaultdict(
        lambda: defaultdict(list),
    )
    for name, axes in target_dependencies.items():
        if name in ragged_meta or axes != axes_mapping.get(name):
            continue
        if name in inputs:
            array = inputs[name]
            array = maybe_load_data(array)
        elif load_intermediate:
            array = data_loader(name)
        else:
            continue

        array = _maybe_to_array(array)
        array = _reshape_if_needed(array, name, axes_mapping)
        coord_mapping[axes][name].append(array)

    coords = _build_coords_from_mapping(coord_mapping)

    data = _maybe_to_array(data)
    data = _reshape_if_needed(data, output_name, axes_mapping)

    return xr.DataArray(data, coords=coords, dims=axes_mapping[output_name], name=output_name)


def _maybe_to_array(x: Any) -> np.ndarray | Any:
    """Convert an iterable to an array."""
    if isinstance(x, (np.ndarray, RaggedArray)):
        return x
    shape = infer_shape(x)
    if shape == ():
        return x
    arr = np.empty(shape, dtype=object)
    arr[:] = x
    return arr


def _reshape_if_needed(array: Any, name: str, axes_mapping: dict[str, tuple[str, ...]]) -> Any:
    """Reshape N-D array to match mapspec dimensionality using object arrays."""
    dims = axes_mapping.get(name)
    if not isinstance(array, np.ndarray) or not dims or array.ndim <= len(dims):
        return array
    expected_shape = array.shape[: len(dims)]
    new_array = np.empty(expected_shape, dtype=object)
    for index in np.ndindex(expected_shape):
        new_array[index] = array[index]
    return new_array


def _xarray_dataset(
    mapspecs: list[MapSpec],
    inputs: dict[str, Any],
    *,
    data_loader: Callable[[str], Any],
    output_names: list[str],
    load_intermediate: bool = True,
) -> xr.Dataset:
    """Load the xarray dataset."""
    ragged_meta = _ragged_meta_for_xarray(mapspecs, inputs)
    mapspec_output_names = [n for ms in mapspecs for n in ms.output_names if n in output_names]
    single_output_names = [n for n in output_names if n not in mapspec_output_names]
    data_arrays = {
        name: _xarray(
            name,
            mapspecs,
            inputs,
            data_loader,
            load_intermediate=load_intermediate,
            ragged_meta=ragged_meta,
        )
        for name in mapspec_output_names
    }
    all_coords = {coord for data in data_arrays.values() for coord in data.coords}
    # Remove the DataArrays that are already appear in other DataArrays' coords
    to_merge = [v for k, v in data_arrays.items() if k not in all_coords]
    ragged_parent_indices: dict[str, dict[str, np.ndarray]] = {}
    for da in to_merge:
        if _RAGGED_PARENT_INDICES_ATTR in da.attrs:
            ragged_parent_indices.update(da.attrs[_RAGGED_PARENT_INDICES_ATTR])
    ds = xr.merge(to_merge, compat="override")
    if ragged_parent_indices:
        ds.attrs[_RAGGED_PARENT_INDICES_ATTR] = ragged_parent_indices
    elif _RAGGED_PARENT_INDICES_ATTR in ds.attrs:
        del ds.attrs[_RAGGED_PARENT_INDICES_ATTR]
    for name in single_output_names:
        array = data_loader(name)
        array = _maybe_to_array(array)
        if isinstance(array, np.ndarray):
            # Wrap in DimensionlessArray to avoid xarray trying to interpret
            # the data and requiring dimensions, resulting in an error
            ds[name] = ((), DimensionlessArray(array))
        else:
            # Create a 0-D object array by assigning to an empty array.
            # This prevents numpy from iterating over objects with __getitem__
            # (which would produce unexpected array shapes).
            scalar_array = np.empty((), dtype=object)
            scalar_array[()] = array
            ds[name] = ((), scalar_array)
    return ds


@dataclass
class DimensionlessArray:
    """A class to represent an array without dimensions."""

    arr: np.ndarray


def _split_tuple_columns(df: pd.DataFrame) -> pd.DataFrame:
    result_df = df.copy()
    tuple_columns = [col for col in df.columns if ":" in col]
    for col in tuple_columns:
        new_col_names = col.split(":")
        for i, new_col in enumerate(new_col_names):
            if len(df) == 0:
                result_df[new_col] = pd.Series(dtype=object)
            else:
                result_df[new_col] = df[col].apply(lambda x: x[i])  # noqa: B023
        result_df = result_df.drop(col, axis=1)
    return result_df


def _unwrap_scalar_value(val: Any) -> Any:
    if isinstance(val, np.ndarray) and val.ndim == 0:
        val = val.item()
    if isinstance(val, DimensionlessArray):
        val = val.arr
    return val


def _unwrap_dimensionless_columns(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) == 0:
        return df
    for col in df.columns:
        first_valid = df[col].dropna()
        if not first_valid.empty and isinstance(first_valid.iloc[0], DimensionlessArray):
            df[col] = df[col].apply(lambda x: x.arr if isinstance(x, DimensionlessArray) else x)
    return df


def _subset_dataset(ds: xr.Dataset, var_names: list[str]) -> xr.Dataset:
    sub = ds[var_names]
    used_dims = set(sub.dims)
    drop_coords = [c for c in sub.coords if not (set(sub.coords[c].dims) <= used_dims)]
    if drop_coords:
        sub = sub.drop_vars(drop_coords)
    return sub


def _sub_dataset_to_frame(
    sub_ds: xr.Dataset,
    *,
    ragged_parent_indices: dict[str, dict[str, np.ndarray]],
) -> tuple[pd.DataFrame, dict[str, str]]:
    pos_coords: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    dim_to_pos_col: dict[str, str] = {}
    ragged_dim_pos_cols: dict[str, str] = {}
    for idx, dim in enumerate(sub_ds.dims):
        dim_str = str(dim)
        if _parse_ragged_dim(dim_str) is not None:
            col = f"{_RAGGED_POS_PREFIX}{idx}"
            ragged_dim_pos_cols[dim_str] = col
        else:
            col = f"{_POS_COL_PREFIX}{dim_str}"
            dim_to_pos_col[dim_str] = col
        pos_coords[col] = ((dim_str,), np.arange(sub_ds.sizes[dim_str], dtype=np.int64))

    ds_with_pos = sub_ds.assign_coords(pos_coords)
    df = ds_with_pos.to_dataframe()
    index_coords = [name for name in df.index.names if name in sub_ds.coords]
    if index_coords:
        df = df.reset_index(level=index_coords)
    df = df.reset_index(drop=True)
    df = _unwrap_dimensionless_columns(df)
    df = _split_tuple_columns(df)

    for ragged_dim, r_pos_col in ragged_dim_pos_cols.items():
        parent_map = ragged_parent_indices.get(ragged_dim)
        if parent_map is not None:
            r_positions = df[r_pos_col].to_numpy(dtype=np.int64)
            for p_ax, p_indices in parent_map.items():
                if len(p_indices) == sub_ds.sizes[ragged_dim]:
                    p_col = f"{_POS_COL_PREFIX}{p_ax}"
                    df[p_col] = (
                        p_indices[r_positions]
                        if len(r_positions) > 0
                        else np.empty(0, dtype=np.int64)
                    )
                    dim_to_pos_col[p_ax] = p_col
        df = df.drop(columns=[r_pos_col])

    return df, dim_to_pos_col


def _merge_normalized_frames(
    frames: list[tuple[pd.DataFrame, dict[str, str], set[str]]],
    *,
    has_parent_index_metadata: bool,
) -> tuple[pd.DataFrame, dict[str, str], set[str]]:
    merged_df, merged_pos, merged_data_vars = frames[0]
    for next_df, next_pos, next_data_vars in frames[1:]:
        shared_dims = sorted(set(merged_pos) & set(next_pos))
        if shared_dims:
            join_cols = [merged_pos[d] for d in shared_dims]
            overlap_cols = [
                col
                for col in next_df.columns
                if col in merged_df.columns
                and col not in join_cols
                and not col.startswith(_POS_COL_PREFIX)
            ]
            rename_right = {col: f"__pipefunc_right__{col}" for col in overlap_cols}
            right_prepared = next_df.rename(columns=rename_right)
            merged_df = merged_df.merge(right_prepared, on=join_cols, how="outer")
            for col, r_col in rename_right.items():
                merged_df[col] = merged_df[col].where(merged_df[col].notna(), merged_df[r_col])
                merged_df = merged_df.drop(columns=[r_col])
        else:
            fallback_coords = (
                []
                if has_parent_index_metadata
                else [
                    col
                    for col in next_df.columns
                    if col in merged_df.columns
                    and col not in merged_data_vars
                    and col not in next_data_vars
                    and not col.startswith(_POS_COL_PREFIX)
                ]
            )
            if fallback_coords:
                merged_df = merged_df.merge(next_df, on=fallback_coords, how="outer")
            else:
                merged_df = merged_df.merge(next_df, how="cross")
        merged_pos = {**merged_pos, **next_pos}
        merged_data_vars = merged_data_vars | next_data_vars
    return merged_df, merged_pos, merged_data_vars


def _partition_dataset_vars(
    ds: xr.Dataset,
    ragged_dims_set: set[str],
) -> tuple[list[str], list[str], dict[tuple[str, ...], list[str]]]:
    scalar_vars: list[str] = []
    regular_vars: list[str] = []
    ragged_groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for var_name in ds.data_vars:
        name = str(var_name)
        var_dims = tuple(str(d) for d in ds[name].dims)
        if not var_dims:
            scalar_vars.append(name)
        elif var_ragged := tuple(d for d in var_dims if d in ragged_dims_set):
            ragged_groups[var_ragged].append(name)
        else:
            regular_vars.append(name)
    return scalar_vars, regular_vars, ragged_groups


def _fill_and_drop_position_cols(
    df: pd.DataFrame,
    dim_pos_map: dict[str, str],
    data_vars: set[str],
) -> pd.DataFrame:
    for dim_name, pos_col in dim_pos_map.items():
        if dim_name in df.columns and dim_name not in data_vars and df[dim_name].isna().any():
            df[dim_name] = df[dim_name].where(df[dim_name].notna(), df[pos_col])
            if df[dim_name].notna().all() and pd.api.types.is_float_dtype(df[dim_name].dtype):
                df[dim_name] = df[dim_name].astype(np.int64)
    pos_cols = [c for c in df.columns if c.startswith(_POS_COL_PREFIX)]
    return df.drop(columns=pos_cols) if pos_cols else df


def _attach_scalar_vars(df: pd.DataFrame, ds: xr.Dataset, scalar_vars: list[str]) -> pd.DataFrame:
    n_rows = len(df)
    for name in scalar_vars:
        if name in df.columns:
            continue
        val = _unwrap_scalar_value(ds[name].data)
        if n_rows == 0:
            df[name] = pd.Series([], dtype=object)
        elif isinstance(val, (np.ndarray, RaggedArray)):
            df[name] = pd.Series([val] * n_rows, dtype=object)
        else:
            df[name] = [val] * n_rows
    return df


def _ragged_dataset_to_dataframe(ds: xr.Dataset, ragged_dims: list[str]) -> pd.DataFrame:
    ragged_parent_indices: dict[str, dict[str, np.ndarray]] = ds.attrs.get(
        _RAGGED_PARENT_INDICES_ATTR,
        {},
    )
    scalar_vars, regular_vars, ragged_groups = _partition_dataset_vars(ds, set(ragged_dims))

    frames: list[tuple[pd.DataFrame, dict[str, str], set[str]]] = []
    if regular_vars:
        df_reg, pos_reg = _sub_dataset_to_frame(
            _subset_dataset(ds, regular_vars),
            ragged_parent_indices=ragged_parent_indices,
        )
        frames.append((df_reg, pos_reg, set(regular_vars)))

    for group_key in sorted(ragged_groups):
        group_vars = ragged_groups[group_key]
        df_rag, pos_rag = _sub_dataset_to_frame(
            _subset_dataset(ds, group_vars),
            ragged_parent_indices=ragged_parent_indices,
        )
        frames.append((df_rag, pos_rag, set(group_vars)))

    if not frames:
        data = {name: [_unwrap_scalar_value(ds[name].data)] for name in scalar_vars}
        return pd.DataFrame(data)

    has_metadata = all(d in ragged_parent_indices for d in ragged_dims)
    merged_df, merged_pos, merged_data_vars = _merge_normalized_frames(
        frames,
        has_parent_index_metadata=has_metadata,
    )
    merged_df = _fill_and_drop_position_cols(merged_df, merged_pos, merged_data_vars)
    merged_df = _attach_scalar_vars(merged_df, ds, scalar_vars)
    return merged_df.reset_index(drop=True)


def xarray_dataset_to_dataframe(ds: xr.Dataset) -> pd.DataFrame:
    """Convert an xarray dataset to a pandas dataframe.

    When ragged composite dimensions (e.g. ``i:j*``) are present alongside
    parent-level variables (e.g. on ``i``), variables are normalized separately
    and combined via an outer relational join on shared parent axis positions
    so parent-level rows without ragged entries are preserved without taking a
    Cartesian product.
    """
    ragged_dims = [str(dim) for dim in ds.dims if _parse_ragged_dim(str(dim)) is not None]
    if ragged_dims:
        return _ragged_dataset_to_dataframe(ds, ragged_dims)

    if not ds.coords:
        # Return a single row dataframe if there are no coordinates
        data = {
            data_var: [_unwrap_scalar_value(value.data)] for data_var, value in ds.data_vars.items()
        }
        return pd.DataFrame(data)
    df = ds.to_dataframe().reset_index(drop=True)
    # Identify if a column is a DimensionlessArray
    for col in df.columns:
        if isinstance(df[col].iloc[0], DimensionlessArray):
            df[col] = df[col].apply(lambda x: x.arr)
    return _split_tuple_columns(df)


def _create_multiindex(
    arrays: list[Any],
    *,
    names: list[str],
) -> pd.MultiIndex:
    """Create a pandas MultiIndex, with a fallback for unhashable types.

    Attempts to use `pandas.MultiIndex.from_arrays`, which is fast but requires
    hashable elements. If that fails with a `TypeError`, it falls back to assuming
    that items within each array are unique.
    """
    try:
        return pd.MultiIndex.from_arrays(arrays, names=names)
    except TypeError:
        # This path assumes that items within each array are unique.
        codes = [range(len(arr)) for arr in arrays]
        levels = [pd.Index(arr) for arr in arrays]
        return pd.MultiIndex(
            levels=levels,
            codes=codes,
            names=names,
            verify_integrity=False,
        )
