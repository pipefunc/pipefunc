from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeGuard, TypeVar

import numpy as np

from pipefunc._utils import at_least_tuple

from ._mapspec import (
    MapSpec,
    RaggedArrayMeta,
    _get_common_dim,
    _get_output_dim,
    analyze_ragged_mapspecs,
    array_shape,
)
from ._ragged import RaggedArray, RaggedLayout, join_ragged_layouts

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from pipefunc import PipeFunc, Pipeline
    from pipefunc._pipeline._types import OUTPUT_TYPE

    from ._types import ShapeDict, ShapeTuple, UserShapeDict


class Shapes(NamedTuple):
    shapes: dict[OUTPUT_TYPE, ShapeTuple]
    masks: dict[OUTPUT_TYPE, tuple[bool, ...]]


def has_ragged_activity(
    mapspecs: Sequence[MapSpec],
    inputs: Mapping[str, Any] | None = None,
    defaults: Mapping[str, Any] | None = None,
) -> bool:
    """Return whether a pipeline run involves any ragged MapSpecs or root ``RaggedArray``s."""
    if any(ms.has_ragged for ms in mapspecs):
        return True
    if inputs and any(isinstance(v, RaggedArray) for v in inputs.values()):
        return True
    return bool(defaults and any(isinstance(v, RaggedArray) for v in defaults.values()))


def extract_root_ragged_inputs(
    root_args: Iterable[str],
    inputs: Mapping[str, Any],
    defaults: Mapping[str, Any] | None = None,
) -> dict[str, RaggedArray]:
    """Collect root input values (from ``inputs`` or ``defaults``) that are ``RaggedArray``s."""
    result: dict[str, RaggedArray] = {}
    for p in root_args:
        if p in inputs:
            val = inputs[p]
        elif defaults is not None and p in defaults:
            val = defaults[p]
        else:
            continue
        if isinstance(val, RaggedArray):
            result[p] = val
    return result


def analyze_pipeline_ragged_meta(
    pipeline: Pipeline,
    inputs: Mapping[str, Any],
    internal_shapes: Mapping[str, Any] | None = None,
    *,
    mapspecs: Sequence[MapSpec] | None = None,
) -> dict[str, RaggedArrayMeta]:
    """Analyze pipeline MapSpecs and root ragged inputs once."""
    ms = pipeline.mapspecs(ordered=False) if mapspecs is None else mapspecs
    if not has_ragged_activity(ms, inputs, pipeline.defaults):
        return {}
    root_args = set(pipeline.topological_generations.root_args)
    root_ragged = extract_root_ragged_inputs(root_args, inputs, pipeline.defaults)
    return analyze_ragged_mapspecs(
        ms,
        internal_shapes,
        produced_names=pipeline.all_output_names,
        root_ragged_inputs=root_ragged,
    )


def normalize_ragged_inputs(
    pipeline: Pipeline,
    inputs: dict[str, Any],
    *,
    ragged_meta: dict[str, RaggedArrayMeta] | None = None,
) -> tuple[dict[str, Any], dict[str, RaggedLayout]]:
    """Normalize root ragged inputs into ``RaggedArray`` instances and return their layouts."""
    if ragged_meta is None:
        ragged_meta = analyze_pipeline_ragged_meta(pipeline, inputs)
    if not ragged_meta:
        return inputs, {}

    root_args = set(pipeline.topological_generations.root_args)
    normalized = dict(inputs)
    root_layouts: dict[str, RaggedLayout] = {}
    for p in root_args:
        if p not in ragged_meta:
            continue
        meta = ragged_meta[p]
        raw = normalized[p] if p in normalized else pipeline.defaults[p]
        ra = _coerce_root_ragged_input(raw, meta)
        if p in normalized:
            normalized[p] = ra
        root_layouts[p] = ra.layout
    return normalized, root_layouts


def _coerce_root_ragged_input(value: Any, meta: RaggedArrayMeta) -> RaggedArray:
    from pipefunc.helpers import FileValue

    if isinstance(value, FileValue):
        value = value.load()
    if isinstance(value, RaggedArray):
        if len(value.parent_shape) != len(meta.parent_axes):
            msg = (
                f"Ragged input '{meta.name}' expected {len(meta.parent_axes)} parent dim(s)"
                f" for axes {meta.parent_axes}, got parent_shape {value.parent_shape}."
            )
            raise ValueError(msg)
        if len(value.extra_axes) != len(meta.extra_axes):
            msg = (
                f"Ragged input '{meta.name}' expected {len(meta.extra_axes)} extra dim(s)"
                f" for axes {meta.extra_axes}, got {len(value.extra_axes)}."
            )
            raise ValueError(msg)
        if value.logical_axes.index(value.ragged_axis) != meta.logical_axes.index(meta.ragged_axis):
            msg = (
                f"Ragged input '{meta.name}' has ragged axis at dimension"
                f" {value.logical_axes.index(value.ragged_axis)}, expected dimension"
                f" {meta.logical_axes.index(meta.ragged_axis)} for axes {meta.logical_axes}."
            )
            raise ValueError(msg)
        val_parent_pos = tuple(value.logical_axes.index(ax) for ax in value.parent_axes)
        meta_parent_pos = tuple(meta.logical_axes.index(ax) for ax in meta.parent_axes)
        if val_parent_pos != meta_parent_pos:
            msg = (
                f"Ragged input '{meta.name}' has parent axis(es) at dimension(s)"
                f" {val_parent_pos}, expected {meta_parent_pos} for axes {meta.logical_axes}."
            )
            raise ValueError(msg)
        val_extra_pos = tuple(value.logical_axes.index(ax) for ax in value.extra_axes)
        meta_extra_pos = tuple(meta.logical_axes.index(ax) for ax in meta.extra_axes)
        flat_data = value.flat_data
        if val_extra_pos != meta_extra_pos:
            perm = [0, *(1 + val_extra_pos.index(p) for p in meta_extra_pos)]
            flat_data = np.transpose(flat_data, perm)
        layout = value.layout.rebind_axes(meta.parent_axes, meta.ragged_axis)
        return RaggedArray(
            flat_data,
            layout,
            logical_axes=meta.logical_axes,
            extra_axes=meta.extra_axes,
        )
    if meta.extra_axes:
        r_pos = meta.logical_axes.index(meta.ragged_axis)
        if any(meta.logical_axes.index(ax) < r_pos for ax in meta.extra_axes):
            msg = (
                f"Column slicing across ragged axis '{meta.ragged_axis}*' is not supported"
                f" for plain nested sequence input '{meta.name}'; pass a `RaggedArray` with"
                " explicit `extra_axes` if the sliced leading axis is a broadcast/extra axis."
            )
            raise ValueError(msg)
        msg = (
            f"Ragged input '{meta.name}' has extra axes {meta.extra_axes};"
            " pass a `RaggedArray` instance."
        )
        raise TypeError(msg)
    return RaggedArray.from_nested(
        value,
        parent_axes=meta.parent_axes,
        ragged_axis=meta.ragged_axis,
        name=meta.name,
    )


def _input_shapes_and_masks(
    pipeline: Pipeline,
    inputs: dict[str, Any],
) -> Shapes:
    input_parameters = set(pipeline.topological_generations.root_args)
    inputs_with_defaults = pipeline.defaults | inputs
    # The type of the shapes is `int | Literal["?"]` but we only use ints in this function
    shapes: dict[OUTPUT_TYPE, ShapeTuple] = {
        p: array_shape(inputs_with_defaults[p], p)
        for p in input_parameters
        if p in pipeline.mapspec_names
    }
    masks = {name: len(shape) * (True,) for name, shape in shapes.items()}
    return Shapes(shapes, masks)


def shape_and_mask_from_mapspec(
    mapspec: MapSpec,
    shapes: dict[OUTPUT_TYPE, ShapeTuple],
    internal_shapes: ShapeDict,
) -> tuple[ShapeTuple, tuple[bool, ...]]:
    """Determine the shape and mask from a mapspec.

    Only requires the key-value pairs (need to be resolved) in `shapes` that appear in
    `mapspec.input_names` and `mapspec.output_names`.
    """
    input_shapes = {p: shapes[p] for p in mapspec.input_names if p in shapes}
    output_shapes = {p: internal_shapes[p] for p in mapspec.output_names if p in internal_shapes}
    output_shape, mask = mapspec.shape(input_shapes, output_shapes)  # type: ignore[arg-type]
    return output_shape, mask


def logical_shape_for_ragged(
    meta: RaggedArrayMeta,
    parent_shape: ShapeTuple,
    extra_dims: ShapeTuple,
) -> ShapeTuple:
    """Build logical shape tuple matching ``meta.logical_axes`` with ``'?'`` at ``ragged_axis``."""
    dim_by_axis: dict[str, int | Literal["?"]] = {
        **dict(zip(meta.parent_axes, parent_shape)),
        meta.ragged_axis: "?",
        **dict(zip(meta.extra_axes, extra_dims)),
    }
    return tuple(dim_by_axis[ax] for ax in meta.logical_axes)


def resolve_axis_in_mapspec(
    ms: MapSpec,
    axis: str,
    logical_shapes: Mapping[str, ShapeTuple],
) -> int | Literal["?"]:
    """Resolve ``axis`` strictly across ``ms.inputs`` (MapSpec-scoped, matching ``main``)."""
    relevant = [x for x in ms.inputs if axis in x.indices and x.name in logical_shapes]
    if not relevant:
        return "?"
    return _get_common_dim(relevant, axis, logical_shapes)


def _validate_mapspec_input_ranks(
    ms: MapSpec,
    logical_shapes: Mapping[str, ShapeTuple],
) -> None:
    for spec in ms.inputs:
        sh = logical_shapes.get(spec.name)
        if sh is not None and len(sh) != len(spec.axes):
            msg = f"Expecting array of rank {len(spec.axes)}, but got shape {sh} for `{spec.name}`."
            raise ValueError(msg)


def _resolve_producer_step_shapes(
    ms: MapSpec,
    output_key: OUTPUT_TYPE,
    ragged_meta: Mapping[str, RaggedArrayMeta],
    ragged_layouts: Mapping[str, RaggedLayout],
    *,
    shapes: dict[OUTPUT_TYPE, ShapeTuple],
    masks: dict[OUTPUT_TYPE, tuple[bool, ...]],
    logical_shapes: dict[str, ShapeTuple],
) -> None:
    ax_dims = {ax: resolve_axis_in_mapspec(ms, ax, logical_shapes) for ax in ms.input_indices}
    for o in ms.outputs:
        if o.has_ragged:
            m = ragged_meta[o.name]
            layout = ragged_layouts.get(o.name)
            if layout is not None:
                parent_shape: ShapeTuple = layout.parent_shape
            else:
                parent_shape = tuple(ax_dims[ax] for ax in m.parent_axes)
            total_dim: int | Literal["?"] = layout.total if layout is not None else "?"
            shapes[o.name] = (total_dim,)
            masks[o.name] = (True,)
            logical_shapes[o.name] = logical_shape_for_ragged(m, parent_shape, ())
        else:
            reg_shape: ShapeTuple = tuple(ax_dims[ax] for ax in o.indices)
            shapes[o.name] = reg_shape
            masks[o.name] = (True,) * len(reg_shape)
            logical_shapes[o.name] = reg_shape
    primary = ms._primary_output.name
    shapes[output_key] = shapes[primary]
    masks[output_key] = masks[primary]


def _resolve_consumer_step_shapes(
    ms: MapSpec,
    output_key: OUTPUT_TYPE,
    internal: ShapeDict,
    ragged_meta: Mapping[str, RaggedArrayMeta],
    ragged_layouts: Mapping[str, RaggedLayout],
    *,
    shapes: dict[OUTPUT_TYPE, ShapeTuple],
    masks: dict[OUTPUT_TYPE, tuple[bool, ...]],
    logical_shapes: dict[str, ShapeTuple],
) -> None:
    r = ms.ragged_axis
    assert r is not None
    ax_dims = {
        ax: resolve_axis_in_mapspec(ms, ax, logical_shapes) for ax in ms.input_indices if ax != r
    }
    ragged_ins = [s for s in ms.inputs if s.has_ragged]
    primary_out = ms.outputs[0].name
    primary_meta = ragged_meta[primary_out]
    if primary_out in ragged_layouts:
        total_dim: int | Literal["?"] = ragged_layouts[primary_out].total
    elif all(s.name in ragged_layouts for s in ragged_ins):
        joined = join_ragged_layouts(
            [s.name for s in ragged_ins],
            [ragged_layouts[s.name] for s in ragged_ins],
            parent_axes=primary_meta.parent_axes,
            ragged_axis=primary_meta.ragged_axis,
            context=str(ms),
        )
        total_dim = joined.total
    else:
        total_dim = "?"

    for o in ms.outputs:
        m = ragged_meta[o.name]
        parent_shape: ShapeTuple = tuple(ax_dims[ax] for ax in m.parent_axes)
        ext_dims: ShapeTuple = tuple(ax_dims[ax] for ax in m.extra_external_axes)
        int_dims: ShapeTuple = tuple(
            _get_output_dim(o, internal, i) for i in range(len(m.internal_axes))
        )
        out_shape: ShapeTuple = (total_dim, *ext_dims, *int_dims)
        out_mask = (True,) * (1 + len(ext_dims)) + (False,) * len(int_dims)
        shapes[o.name] = out_shape
        masks[o.name] = out_mask
        logical_shapes[o.name] = logical_shape_for_ragged(m, parent_shape, (*ext_dims, *int_dims))
    shapes[output_key] = shapes[primary_out]
    masks[output_key] = masks[primary_out]


def _resolve_regular_step_shapes(
    ms: MapSpec,
    output_key: OUTPUT_TYPE,
    internal: ShapeDict,
    *,
    shapes: dict[OUTPUT_TYPE, ShapeTuple],
    masks: dict[OUTPUT_TYPE, tuple[bool, ...]],
    logical_shapes: dict[str, ShapeTuple],
) -> None:
    in_shapes: ShapeDict = {p: logical_shapes[p] for p in ms.input_names if p in logical_shapes}
    for o in ms.outputs:
        spec_for_out = ms if len(ms.outputs) == 1 else MapSpec(ms.inputs, (o,))
        out_internal: ShapeDict = {o.name: internal[o.name]} if o.name in internal else {}
        reg_shape, reg_mask = spec_for_out.shape(in_shapes, out_internal)
        shapes[o.name] = reg_shape
        masks[o.name] = reg_mask
        logical_shapes[o.name] = reg_shape
    primary = ms.outputs[0].name
    shapes[output_key] = shapes[primary]
    masks[output_key] = masks[primary]


def resolve_ragged_shapes(
    mapspecs: Sequence[MapSpec],
    ragged_meta: Mapping[str, RaggedArrayMeta],
    internal: ShapeDict,
    *,
    root_storage_shapes: Mapping[str, ShapeTuple],
    root_logical_shapes: Mapping[str, ShapeTuple],
    ragged_layouts: Mapping[str, RaggedLayout],
    output_name_mapping: Mapping[tuple[str, ...], OUTPUT_TYPE],
) -> tuple[
    dict[OUTPUT_TYPE, ShapeTuple],
    dict[OUTPUT_TYPE, tuple[bool, ...]],
    dict[str, ShapeTuple],
]:
    """Unified MapSpec-scoped shape resolver for pipelines with ragged arrays.

    Returns ``(storage_shapes, masks, logical_shapes)``.
    """
    shapes: dict[OUTPUT_TYPE, ShapeTuple] = {}
    masks: dict[OUTPUT_TYPE, tuple[bool, ...]] = {}
    logical_shapes: dict[str, ShapeTuple] = dict(root_logical_shapes)
    for name, sh in root_storage_shapes.items():
        shapes[name] = sh
        masks[name] = (True,) * len(sh)

    for ms in mapspecs:
        _validate_mapspec_input_ranks(ms, logical_shapes)
        output_key = output_name_mapping[ms.output_names]
        if ms.is_ragged_producer:
            _resolve_producer_step_shapes(
                ms,
                output_key,
                ragged_meta,
                ragged_layouts,
                shapes=shapes,
                masks=masks,
                logical_shapes=logical_shapes,
            )
        elif ms.is_ragged_consumer:
            _resolve_consumer_step_shapes(
                ms,
                output_key,
                internal,
                ragged_meta,
                ragged_layouts,
                shapes=shapes,
                masks=masks,
                logical_shapes=logical_shapes,
            )
        else:
            _resolve_regular_step_shapes(
                ms,
                output_key,
                internal,
                shapes=shapes,
                masks=masks,
                logical_shapes=logical_shapes,
            )
    return shapes, masks, logical_shapes


def _regular_map_shapes(
    pipeline: Pipeline,
    inputs: dict[str, Any],
    internal: ShapeDict,
    mapspec_funcs: Sequence[PipeFunc],
) -> Shapes:
    shapes: dict[OUTPUT_TYPE, ShapeTuple] = {}
    masks: dict[OUTPUT_TYPE, tuple[bool, ...]] = {}
    input_shapes, input_masks = _input_shapes_and_masks(pipeline, inputs)
    shapes.update(input_shapes)
    masks.update(input_masks)

    for func in mapspec_funcs:
        assert func.mapspec is not None  # mypy
        output_shape, mask = shape_and_mask_from_mapspec(func.mapspec, shapes, internal)
        shapes[func.output_name] = output_shape
        masks[func.output_name] = mask
        if isinstance(func.output_name, tuple):
            for output_name in func.output_name:
                shapes[output_name] = output_shape
                masks[output_name] = mask

    assert all(k in shapes for k in pipeline.mapspec_names if k not in internal)
    return Shapes(shapes, masks)


def map_shapes_with_logical(
    pipeline: Pipeline,
    inputs: dict[str, Any],
    internal_shapes: UserShapeDict | None = None,
    *,
    ragged_meta: dict[str, RaggedArrayMeta] | None = None,
) -> tuple[Shapes, dict[str, ShapeTuple]]:
    """Compute storage shapes/masks and MapSpec-scoped logical shapes."""
    if internal_shapes is None:
        internal_shapes = {}
    internal = {k: at_least_tuple(v) for k, v in internal_shapes.items()}
    mapspec_funcs = [f for f in pipeline.sorted_functions if f.mapspec]
    mapspecs = [f.mapspec for f in mapspec_funcs if f.mapspec is not None]

    if ragged_meta is None:
        ragged_meta = analyze_pipeline_ragged_meta(pipeline, inputs, internal, mapspecs=mapspecs)

    if not ragged_meta:
        result = _regular_map_shapes(pipeline, inputs, internal, mapspec_funcs)
        logical = {k: v for k, v in result.shapes.items() if isinstance(k, str)}
        return result, logical

    root_args = set(pipeline.topological_generations.root_args)
    inputs_with_defaults = pipeline.defaults | inputs

    root_storage_shapes: dict[str, ShapeTuple] = {}
    root_logical_shapes: dict[str, ShapeTuple] = {}
    root_layouts: dict[str, RaggedLayout] = {}
    for p in root_args:
        if p not in pipeline.mapspec_names:
            continue
        if p in ragged_meta:
            m = ragged_meta[p]
            ra = _coerce_root_ragged_input(inputs_with_defaults[p], m)
            root_layouts[p] = ra.layout
            extra_dims: ShapeTuple = tuple(int(s) for s in ra.flat_data.shape[1:])
            root_storage_shapes[p] = (ra.total, *extra_dims)
            root_logical_shapes[p] = logical_shape_for_ragged(m, ra.parent_shape, extra_dims)
        else:
            sh = array_shape(inputs_with_defaults[p], p)
            root_storage_shapes[p] = sh
            root_logical_shapes[p] = sh

    output_name_mapping = {at_least_tuple(f.output_name): f.output_name for f in mapspec_funcs}
    r_shapes, r_masks, logical = resolve_ragged_shapes(
        mapspecs,
        ragged_meta,
        internal,
        root_storage_shapes=root_storage_shapes,
        root_logical_shapes=root_logical_shapes,
        ragged_layouts=root_layouts,
        output_name_mapping=output_name_mapping,
    )
    return Shapes(r_shapes, r_masks), logical


def _map_shapes(
    pipeline: Pipeline,
    inputs: dict[str, Any],
    internal_shapes: UserShapeDict | None = None,
    *,
    ragged_meta: dict[str, RaggedArrayMeta] | None = None,
) -> Shapes:
    if ragged_meta is not None and not ragged_meta:
        internal = (
            {k: at_least_tuple(v) for k, v in internal_shapes.items()} if internal_shapes else {}
        )
        mapspec_funcs = [f for f in pipeline.sorted_functions if f.mapspec]
        return _regular_map_shapes(pipeline, inputs, internal, mapspec_funcs)
    return map_shapes_with_logical(
        pipeline,
        inputs,
        internal_shapes,
        ragged_meta=ragged_meta,
    )[0]


def map_shapes(
    pipeline: Pipeline,
    inputs: dict[str, Any],
    internal_shapes: UserShapeDict | None = None,
) -> Shapes:
    return _map_shapes(pipeline, inputs, internal_shapes)


S = TypeVar("S")


def internal_shape_from_mask(shape: tuple[S, ...], mask: tuple[bool, ...]) -> tuple[S, ...]:
    return tuple(s for s, m in zip(shape, mask) if not m)


def external_shape_from_mask(shape: tuple[S, ...], mask: tuple[bool, ...]) -> tuple[S, ...]:
    return tuple(s for s, m in zip(shape, mask) if m)


def shape_is_resolved(shape: ShapeTuple) -> TypeGuard[tuple[int, ...]]:
    return all(isinstance(i, int) for i in shape)
