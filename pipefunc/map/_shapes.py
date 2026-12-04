from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeGuard, TypeVar

from pipefunc._utils import at_least_tuple

from ._mapspec import MapSpec, RaggedArrayMeta, analyze_ragged_mapspecs, array_shape
from ._ragged import RaggedArray, RaggedLayout

if TYPE_CHECKING:
    from pipefunc import Pipeline
    from pipefunc._pipeline._types import OUTPUT_TYPE

    from ._types import ShapeDict, ShapeTuple, UserShapeDict


class Shapes(NamedTuple):
    shapes: dict[OUTPUT_TYPE, ShapeTuple]
    masks: dict[OUTPUT_TYPE, tuple[bool, ...]]


def normalize_ragged_inputs(
    pipeline: Pipeline,
    inputs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, RaggedLayout]]:
    """Normalize root ragged inputs into ``RaggedArray`` instances and return their layouts."""
    mapspecs = [f.mapspec for f in pipeline.sorted_functions if f.mapspec]
    ragged_meta = analyze_ragged_mapspecs(mapspecs)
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
        layout = value.layout.rebind_axes(meta.parent_axes, meta.ragged_axis)
        return RaggedArray(
            value.flat_data,
            layout,
            logical_axes=meta.logical_axes,
            extra_axes=meta.extra_axes,
        )
    if meta.extra_axes:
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


def map_shapes(
    pipeline: Pipeline,
    inputs: dict[str, Any],
    internal_shapes: UserShapeDict | None = None,
) -> Shapes:
    if internal_shapes is None:
        internal_shapes = {}
    internal = {k: at_least_tuple(v) for k, v in internal_shapes.items()}
    mapspec_funcs = [f for f in pipeline.sorted_functions if f.mapspec]
    mapspecs = [f.mapspec for f in mapspec_funcs if f.mapspec is not None]
    ragged_meta = analyze_ragged_mapspecs(mapspecs, internal)
    if ragged_meta:
        return _map_shapes_ragged(pipeline, inputs, internal, ragged_meta)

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


def _record_axis_size(
    axis_sizes: dict[str, int | Literal["?"]],
    axis: str,
    dim: int | Literal["?"],
    source: str,
) -> None:
    if dim == "?":
        axis_sizes.setdefault(axis, "?")
        return
    existing = axis_sizes.get(axis)
    if existing is not None and existing not in ("?", dim):
        msg = f"Dimension mismatch for `{source}` along `{axis}` axis: {existing} vs {dim}."
        raise ValueError(msg)
    axis_sizes[axis] = dim


def _output_internal_dim(
    output_name: str,
    internal: ShapeDict,
    idx: int,
) -> int | Literal["?"]:
    if output_name not in internal:
        return "?"
    spec_shape = internal[output_name]
    if idx >= len(spec_shape):
        msg = f"Internal shape for '{output_name}' is too short."
        raise ValueError(msg)
    dim = spec_shape[idx]
    if not (isinstance(dim, int) or dim == "?"):
        msg = f"Internal shape for '{output_name}' must be a tuple of integers or '?'."
        raise TypeError(msg)
    return dim


def _collect_root_shapes_ragged(
    pipeline: Pipeline,
    inputs: dict[str, Any],
    ragged_meta: dict[str, RaggedArrayMeta],
    *,
    shapes: dict[OUTPUT_TYPE, ShapeTuple],
    masks: dict[OUTPUT_TYPE, tuple[bool, ...]],
    axis_sizes: dict[str, int | Literal["?"]],
    ragged_totals: dict[str, int | Literal["?"]],
) -> None:
    input_parameters = set(pipeline.topological_generations.root_args)
    inputs_with_defaults = pipeline.defaults | inputs
    all_axes = pipeline.mapspec_axes

    for p in input_parameters:
        if p not in pipeline.mapspec_names:
            continue
        if p in ragged_meta:
            m = ragged_meta[p]
            ra = _coerce_root_ragged_input(inputs_with_defaults[p], m)
            for ax, s in zip(m.parent_axes, ra.parent_shape):
                _record_axis_size(axis_sizes, ax, s, p)
            extra_dims = tuple(int(s) for s in ra.flat_data.shape[1:])
            for ax, s in zip(m.extra_axes, extra_dims):
                _record_axis_size(axis_sizes, ax, s, p)
            ragged_totals[p] = ra.total
            flat_shape: ShapeTuple = (ra.total, *extra_dims)
            shapes[p] = flat_shape
            masks[p] = (True,) * len(flat_shape)
        else:
            sh = array_shape(inputs_with_defaults[p], p)
            expected_axes = all_axes[p]
            if len(sh) != len(expected_axes):
                msg = f"Expecting array of rank {len(expected_axes)}, but got shape {sh} for `{p}`."
                raise ValueError(msg)
            for ax, s in zip(expected_axes, sh):
                _record_axis_size(axis_sizes, ax, s, p)
            shapes[p] = sh
            masks[p] = (True,) * len(sh)


def _shapes_for_ragged_producer(
    ms: MapSpec,
    output_name: OUTPUT_TYPE,
    *,
    shapes: dict[OUTPUT_TYPE, ShapeTuple],
    masks: dict[OUTPUT_TYPE, tuple[bool, ...]],
    axis_sizes: dict[str, int | Literal["?"]],
    ragged_totals: dict[str, int | Literal["?"]],
) -> None:
    for o in ms.outputs:
        if o.has_ragged:
            ragged_totals[o.name] = "?"
            shapes[o.name] = ("?",)
            masks[o.name] = (True,)
        else:
            reg_shape: ShapeTuple = tuple(axis_sizes.get(ax, "?") for ax in o.indices)
            shapes[o.name] = reg_shape
            masks[o.name] = (True,) * len(reg_shape)
    primary = ms._primary_output.name
    shapes[output_name] = shapes[primary]
    masks[output_name] = masks[primary]


def _shapes_for_ragged_consumer(
    ms: MapSpec,
    output_name: OUTPUT_TYPE,
    internal: ShapeDict,
    ragged_meta: dict[str, RaggedArrayMeta],
    *,
    shapes: dict[OUTPUT_TYPE, ShapeTuple],
    masks: dict[OUTPUT_TYPE, tuple[bool, ...]],
    axis_sizes: dict[str, int | Literal["?"]],
    ragged_totals: dict[str, int | Literal["?"]],
) -> None:
    ragged_ins = [s.name for s in ms.inputs if s.has_ragged]
    known_totals = {ragged_totals[n] for n in ragged_ins if ragged_totals[n] != "?"}
    if len(known_totals) > 1:
        msg = f"Ragged inputs {ragged_ins} in `{ms}` have mismatched total lengths."
        raise ValueError(msg)
    total_dim: int | Literal["?"] = next(iter(known_totals)) if known_totals else "?"
    for o in ms.outputs:
        m = ragged_meta[o.name]
        ext_dims = tuple(axis_sizes.get(ax, "?") for ax in m.extra_external_axes)
        int_dims = tuple(
            _output_internal_dim(o.name, internal, i) for i in range(len(m.internal_axes))
        )
        for ax, dim in zip(m.internal_axes, int_dims):
            _record_axis_size(axis_sizes, ax, dim, o.name)
        out_shape: ShapeTuple = (total_dim, *ext_dims, *int_dims)
        out_mask = (True,) * (1 + len(ext_dims)) + (False,) * len(int_dims)
        ragged_totals[o.name] = total_dim
        shapes[o.name] = out_shape
        masks[o.name] = out_mask
    primary = ms.outputs[0].name
    shapes[output_name] = shapes[primary]
    masks[output_name] = masks[primary]


def _shapes_for_regular_in_ragged(
    ms: MapSpec,
    output_name: OUTPUT_TYPE,
    internal: ShapeDict,
    *,
    shapes: dict[OUTPUT_TYPE, ShapeTuple],
    masks: dict[OUTPUT_TYPE, tuple[bool, ...]],
    axis_sizes: dict[str, int | Literal["?"]],
) -> None:
    for o in ms.outputs:
        shape_list: list[int | Literal["?"]] = []
        mask_list: list[bool] = []
        int_idx = 0
        for ax in o.indices:
            if ax in ms.input_indices:
                shape_list.append(axis_sizes.get(ax, "?"))
                mask_list.append(True)
            else:
                dim = _output_internal_dim(o.name, internal, int_idx)
                shape_list.append(dim)
                mask_list.append(False)
                _record_axis_size(axis_sizes, ax, dim, o.name)
                int_idx += 1
        shapes[o.name] = tuple(shape_list)
        masks[o.name] = tuple(mask_list)
    primary = ms.outputs[0].name
    shapes[output_name] = shapes[primary]
    masks[output_name] = masks[primary]


def _map_shapes_ragged(
    pipeline: Pipeline,
    inputs: dict[str, Any],
    internal: ShapeDict,
    ragged_meta: dict[str, RaggedArrayMeta],
) -> Shapes:
    shapes: dict[OUTPUT_TYPE, ShapeTuple] = {}
    masks: dict[OUTPUT_TYPE, tuple[bool, ...]] = {}
    axis_sizes: dict[str, int | Literal["?"]] = {}
    ragged_totals: dict[str, int | Literal["?"]] = {}

    _collect_root_shapes_ragged(
        pipeline,
        inputs,
        ragged_meta,
        shapes=shapes,
        masks=masks,
        axis_sizes=axis_sizes,
        ragged_totals=ragged_totals,
    )

    mapspec_funcs = [f for f in pipeline.sorted_functions if f.mapspec]
    for func in mapspec_funcs:
        ms = func.mapspec
        assert ms is not None
        if ms.is_ragged_producer:
            _shapes_for_ragged_producer(
                ms,
                func.output_name,
                shapes=shapes,
                masks=masks,
                axis_sizes=axis_sizes,
                ragged_totals=ragged_totals,
            )
        elif ms.is_ragged_consumer:
            _shapes_for_ragged_consumer(
                ms,
                func.output_name,
                internal,
                ragged_meta,
                shapes=shapes,
                masks=masks,
                axis_sizes=axis_sizes,
                ragged_totals=ragged_totals,
            )
        else:
            _shapes_for_regular_in_ragged(
                ms,
                func.output_name,
                internal,
                shapes=shapes,
                masks=masks,
                axis_sizes=axis_sizes,
            )

    return Shapes(shapes, masks)


S = TypeVar("S")


def internal_shape_from_mask(shape: tuple[S, ...], mask: tuple[bool, ...]) -> tuple[S, ...]:
    return tuple(s for s, m in zip(shape, mask) if not m)


def external_shape_from_mask(shape: tuple[S, ...], mask: tuple[bool, ...]) -> tuple[S, ...]:
    return tuple(s for s, m in zip(shape, mask) if m)


def shape_is_resolved(shape: ShapeTuple) -> TypeGuard[tuple[int, ...]]:
    return all(isinstance(i, int) for i in shape)
