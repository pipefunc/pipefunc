from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple, TypeGuard, TypeVar

from pipefunc._utils import at_least_tuple

from ._mapspec import MapSpec, array_shape
from ._ragged import RaggedArray, ragged_info, view_shapes

if TYPE_CHECKING:
    from pipefunc import Pipeline
    from pipefunc._pipeline._types import OUTPUT_TYPE

    from ._ragged import RaggedInfo, RaggedLayout
    from ._types import ShapeDict, ShapeTuple, UserShapeDict


class Shapes(NamedTuple):
    shapes: dict[OUTPUT_TYPE, ShapeTuple]
    masks: dict[OUTPUT_TYPE, tuple[bool, ...]]


def _ragged_or_array_shape(value: Any, name: str) -> tuple[int, ...]:
    return (value._layout.total,) if isinstance(value, RaggedArray) else array_shape(value, name)


def _input_shapes_and_masks(
    pipeline: Pipeline,
    inputs: dict[str, Any],
    *,
    has_ragged: bool,
) -> Shapes:
    input_parameters = set(pipeline.topological_generations.root_args)
    inputs_with_defaults = pipeline.defaults | inputs
    shape_of = _ragged_or_array_shape if has_ragged else array_shape
    # The type of the shapes is `int | Literal["?"]` but we only use ints in this function
    shapes: dict[OUTPUT_TYPE, ShapeTuple] = {
        p: shape_of(inputs_with_defaults[p], p)
        for p in input_parameters
        if p in pipeline.mapspec_names
    }
    masks = {name: len(shape) * (True,) for name, shape in shapes.items()}
    return Shapes(shapes, masks)


def shape_and_mask_from_mapspec(
    mapspec: MapSpec,
    shapes: dict[OUTPUT_TYPE, ShapeTuple],
    internal_shapes: ShapeDict,
    ragged: tuple[dict[str, RaggedInfo], dict[str, RaggedLayout]] | None = None,
) -> tuple[ShapeTuple, tuple[bool, ...]]:
    """Determine the shape and mask from a mapspec.

    Only requires the key-value pairs (need to be resolved) in `shapes` that appear in
    `mapspec.input_names` and `mapspec.output_names`.
    """
    input_shapes = {p: shapes[p] for p in mapspec.input_names if p in shapes}
    output_shapes = {p: internal_shapes[p] for p in mapspec.output_names if p in internal_shapes}
    if ragged is not None:
        input_shapes.update(view_shapes(mapspec, shapes, *ragged))
        mapspec = mapspec.lowered
    return mapspec.shape(input_shapes, output_shapes)  # type: ignore[arg-type]


def map_shapes(
    pipeline: Pipeline,
    inputs: dict[str, Any],
    internal_shapes: UserShapeDict | None = None,
) -> Shapes:
    if internal_shapes is None:
        internal_shapes = {}
    internal = {k: at_least_tuple(v) for k, v in internal_shapes.items()}
    shapes: dict[OUTPUT_TYPE, ShapeTuple] = {}
    masks: dict[OUTPUT_TYPE, tuple[bool, ...]] = {}
    has_ragged = pipeline._has_ragged_mapspecs
    input_shapes, input_masks = _input_shapes_and_masks(pipeline, inputs, has_ragged=has_ragged)
    shapes.update(input_shapes)
    masks.update(input_masks)

    mapspec_funcs = [f for f in pipeline.sorted_functions if f.mapspec]

    ragged: tuple[dict[str, RaggedInfo], dict[str, RaggedLayout]] | None = None
    if has_ragged:
        info = ragged_info(pipeline.mapspecs())
        layouts = {
            n: inputs[n]._layout for n in info if n in inputs and isinstance(inputs[n], RaggedArray)
        }
        ragged = (info, layouts)
    for func in mapspec_funcs:
        assert func.mapspec is not None  # mypy
        output_shape, mask = shape_and_mask_from_mapspec(func.mapspec, shapes, internal, ragged)
        shapes[func.output_name] = output_shape
        masks[func.output_name] = mask
        if isinstance(func.output_name, tuple):
            for output_name in func.output_name:
                shapes[output_name] = output_shape
                masks[output_name] = mask

    assert all(k in shapes for k in pipeline.mapspec_names if k not in internal)
    return Shapes(shapes, masks)


S = TypeVar("S")


def internal_shape_from_mask(shape: tuple[S, ...], mask: tuple[bool, ...]) -> tuple[S, ...]:
    return tuple(s for s, m in zip(shape, mask) if not m)


def external_shape_from_mask(shape: tuple[S, ...], mask: tuple[bool, ...]) -> tuple[S, ...]:
    return tuple(s for s, m in zip(shape, mask) if m)


def shape_is_resolved(shape: ShapeTuple) -> TypeGuard[tuple[int, ...]]:
    return all(isinstance(i, int) for i in shape)
