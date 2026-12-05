from __future__ import annotations

import importlib.util
import warnings
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np

from pipefunc._utils import is_imported, requires

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pydantic import BaseModel

    from pipefunc import Pipeline
    from pipefunc.map._mapspec import ArraySpec, MapSpec, RaggedArrayMeta
    from pipefunc.map._ragged import RaggedArray

has_griffe = importlib.util.find_spec("griffe") is not None


def pipeline_to_pydantic(pipeline: Pipeline, model_name: str = "InputModel") -> type[BaseModel]:
    """Create a Pydantic model from a pipeline for the root arguments.

    Parameters
    ----------
    pipeline
        The pipeline to create the Pydantic model from.
    model_name
        The name of the Pydantic model.

    """
    requires("pydantic", reason="pydantic_model")
    from pydantic import ConfigDict, Field, create_model

    if has_griffe:
        from pipefunc._pipeline._autodoc import PipelineDocumentation

        doc = PipelineDocumentation.from_pipeline(pipeline)
    else:
        doc = None

    defaults = pipeline.defaults
    parameter_annotations = {}
    root_args = pipeline.root_args()
    field_definitions: dict[str, Any] = {}
    for p in root_args:
        for f in pipeline.functions:
            if p not in f.parameters:
                continue
            if p not in f.parameter_annotations:
                msg = (
                    f"Parameter '{p}' is not annotated, using `typing.Any`."
                    " This may lead to unexpected behavior and incorrect type coercion."
                )
                warnings.warn(msg, stacklevel=2)
            parameter_annotations[p] = f.parameter_annotations.get(p, Any)
    from pipefunc.map._mapspec import analyze_ragged_mapspecs

    mapspecs = pipeline.mapspecs()
    ragged_meta = analyze_ragged_mapspecs(mapspecs, produced_names=pipeline.all_output_names)
    for p in root_args:
        type_annotation = parameter_annotations.get(p, Any)
        type_annotation = _maybe_ndarray_type_annotation_from_mapspec(
            p,
            type_annotation,
            mapspecs,
            ragged_meta=ragged_meta,
        )
        description = None if doc is None else "\n".join(doc.parameters.get(p, []))
        default = defaults.get(p, ...)
        field = Field(default, description=description)
        field_definitions[p] = (type_annotation, field)

    return create_model(
        model_name,
        __config__=ConfigDict(arbitrary_types_allowed=True),
        **field_definitions,
    )


def maybe_pydantic_model_to_dict(x: dict[str, Any] | BaseModel) -> dict[str, Any]:
    """Convert a Pydantic model to a dictionary if needed."""
    if isinstance(x, dict):
        return x
    if not is_imported("pydantic"):  # pragma: no cover
        # Means it is not a Pydantic model
        msg = "Unknown type, expected a Pydantic model or a dictionary."
        raise ValueError(msg)
    import pydantic

    assert isinstance(x, pydantic.BaseModel)
    return model_dump(x)


def _pack_object_array(values: Any, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.empty(shape, dtype=object)

    def _fill(src: Any, prefix: tuple[int, ...], depth: int) -> None:
        if depth == len(shape):
            arr[prefix] = src
            return
        if not isinstance(src, (list, tuple)) or len(src) != shape[depth]:
            msg = f"`values` does not match `values_shape` {shape}."
            raise ValueError(msg)
        for i, item in enumerate(src):
            _fill(item, (*prefix, i), depth + 1)

    _fill(values, (), 0)
    return arr


def _ragged_array_from_payload(payload: Any, *, flat_ndim: int) -> RaggedArray:
    from pipefunc.map._ragged import RaggedArray, RaggedLayout

    values_shape = tuple(int(s) for s in payload.values_shape)
    if len(values_shape) != flat_ndim:
        msg = f"Expected `values_shape` of rank {flat_ndim}, got {values_shape}."
        raise ValueError(msg)
    if any(s < 0 for s in values_shape):
        msg = f"`values_shape` must contain non-negative integers, got {values_shape}."
        raise ValueError(msg)
    if 0 in values_shape:
        raw_arr = np.asarray(payload.values)
        if raw_arr.size != 0:
            msg = f"`values` must be empty when `values_shape` is {values_shape}."
            raise ValueError(msg)
        flat_data = raw_arr.reshape(values_shape)
    else:
        try:
            raw_arr = np.asarray(payload.values)
        except ValueError:
            flat_data = _pack_object_array(payload.values, values_shape)
        else:
            if raw_arr.shape == values_shape:
                flat_data = raw_arr
            elif raw_arr.ndim > flat_ndim and raw_arr.shape[:flat_ndim] == values_shape:
                flat_data = _pack_object_array(payload.values, values_shape)
            else:
                msg = (
                    f"`values` shape {raw_arr.shape} does not match `values_shape` {values_shape}."
                )
                raise ValueError(msg)

    offsets = np.asarray(payload.offsets, dtype=np.int64)
    layout = RaggedLayout(
        parent_axes=tuple(payload.parent_axes),
        parent_shape=tuple(int(s) for s in payload.parent_shape),
        ragged_axis=payload.ragged_axis,
        offsets=offsets,
    )
    logical_axes = tuple(payload.logical_axes)
    extra_axes = (
        tuple(payload.extra_axes)
        if payload.extra_axes is not None
        else tuple(
            ax for ax in logical_axes if ax not in layout.parent_axes and ax != layout.ragged_axis
        )
    )
    return RaggedArray(
        flat_data,
        layout,
        logical_axes=logical_axes,
        extra_axes=extra_axes,
    )


def _extra_axis_ragged_annotation(
    parameter_name: str,
    inner_type: Any,
    flat_ndim: int,
) -> Any:
    from pydantic import AfterValidator, create_model
    from pydantic.functional_serializers import PlainSerializer
    from pydantic.json_schema import SkipJsonSchema

    from pipefunc.map._ragged import RaggedArray

    values_type = _nested_list_type(flat_ndim, inner_type)
    payload_model = create_model(
        f"RaggedArrayPayload_{parameter_name}",
        values=(values_type, ...),
        values_shape=(tuple[int, ...], ...),
        offsets=(list[int], ...),
        parent_shape=(tuple[int, ...], ...),
        parent_axes=(tuple[str, ...], ...),
        ragged_axis=(str, ...),
        logical_axes=(tuple[str, ...], ...),
        extra_axes=(tuple[str, ...] | None, None),
    )

    def _serialize_ragged(x: Any) -> Any:
        if isinstance(x, RaggedArray):
            return payload_model(
                values=x.flat_data.tolist(),
                values_shape=x.flat_data.shape,
                offsets=x.layout.offsets.tolist(),
                parent_shape=x.parent_shape,
                parent_axes=x.parent_axes,
                ragged_axis=x.ragged_axis,
                logical_axes=x.logical_axes,
                extra_axes=x.extra_axes,
            )
        return x

    def _validate_ragged(x: Any) -> RaggedArray:
        if isinstance(x, RaggedArray):
            return x
        return _ragged_array_from_payload(x, flat_ndim=flat_ndim)

    return Annotated[
        SkipJsonSchema[RaggedArray] | payload_model,
        AfterValidator(_validate_ragged),
        PlainSerializer(_serialize_ragged, return_type=payload_model, when_used="json"),
    ]


def _maybe_ndarray_type_annotation_from_mapspec(
    parameter_name: str,
    type_annotation: Any,
    mapspecs: list[MapSpec],
    *,
    ragged_meta: Mapping[str, RaggedArrayMeta] | None = None,
) -> Any:
    array_spec = _select_array_spec(parameter_name, mapspecs)
    if array_spec is None:
        return type_annotation
    from pydantic import AfterValidator
    from pydantic.functional_serializers import PlainSerializer

    ndim = len(array_spec.axes)
    list_type = _nested_list_type(ndim, type_annotation)
    if array_spec.ragged_axes:
        from pydantic.json_schema import SkipJsonSchema

        from pipefunc.map._mapspec import analyze_ragged_mapspecs
        from pipefunc.map._ragged import RaggedArray

        meta_map = analyze_ragged_mapspecs(mapspecs) if ragged_meta is None else ragged_meta
        meta = meta_map.get(parameter_name)
        if meta is not None and meta.extra_axes:
            inner = Any if None in array_spec.axes else type_annotation
            return _extra_axis_ragged_annotation(
                parameter_name,
                inner,
                flat_ndim=1 + len(meta.extra_axes),
            )
        return Annotated[
            SkipJsonSchema[RaggedArray] | list_type,
            PlainSerializer(
                lambda x: x.to_list() if isinstance(x, RaggedArray) else x,
                return_type=list_type,
                when_used="json",
            ),
        ]
    return Annotated[
        list_type,
        AfterValidator(_nd_array_with_ndim(ndim)),
        PlainSerializer(lambda x: x.tolist(), return_type=list_type, when_used="json"),
    ]


def _nested_list_type(ndim: int, inner_type: Any) -> Any:
    """Recursively build a nested list type annotation.

    For ndim == 1, returns list[inner_type].
    For ndim == 2, returns list[list[inner_type]], etc.
    """
    if ndim < 1:  # pragma: no cover
        msg = "ndim must be at least 1"
        raise ValueError(msg)
    if ndim == 1:
        return list[inner_type]
    type_ = _nested_list_type(ndim - 1, inner_type)
    return list[type_]  # type: ignore[valid-type]


def _nd_array_with_ndim(ndim: int) -> Callable[[Any], np.ndarray]:
    def _as_ndarray(value: Any) -> np.ndarray:
        arr = np.asarray(value)
        if arr.ndim != ndim:  # pragma: no cover
            # This should never happen, as the pydantic model should prevent it.
            msg = f"Expected an array with {ndim} dimensions, got {arr.ndim}."
            raise ValueError(msg)
        return arr

    return _as_ndarray


def _select_array_spec(parameter_name: str, mapspecs: list[MapSpec]) -> ArraySpec | None:
    first_match: ArraySpec | None = None
    for m in mapspecs:
        for spec in m.inputs:
            if spec.name == parameter_name:
                if spec.ragged_axes:
                    return spec
                if first_match is None:
                    first_match = spec
    return first_match


def model_dump(model_instance: BaseModel) -> dict[str, Any]:
    """Dump a Pydantic model to a dictionary."""
    with warnings.catch_warnings():
        # Ignores `PydanticSerializationUnexpectedValue`
        # Warning about returning ndarray instead of list (due to _nd_array_with_ndim)
        warnings.filterwarnings("ignore", category=UserWarning)
        return model_instance.model_dump()
