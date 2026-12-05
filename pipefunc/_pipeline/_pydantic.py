from __future__ import annotations

import importlib.util
import itertools
import warnings
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np

from pipefunc._utils import is_imported, prod, requires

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
        for i, item in enumerate(src):
            _fill(item, (*prefix, i), depth + 1)

    _fill(values, (), 0)
    return arr


def _validate_nested_values(
    data: Any,
    shape: tuple[int, ...],
    *,
    field_name: str,
    require_bool: bool = False,
) -> bool:
    leaf_kinds: set[str] = set()
    has_other = False

    def _walk(src: Any, depth: int) -> None:
        nonlocal has_other
        if depth == len(shape):
            if require_bool:
                if not isinstance(src, bool):
                    msg = f"`{field_name}` entries must be booleans."
                    raise ValueError(msg)
                return
            if isinstance(src, bool):
                leaf_kinds.add("bool")
            elif isinstance(src, (int, float, complex)):
                leaf_kinds.add("num")
            elif isinstance(src, str):
                leaf_kinds.add("str")
            elif isinstance(src, bytes):
                leaf_kinds.add("bytes")
            else:
                has_other = True
            return
        if not isinstance(src, (list, tuple)) or len(src) != shape[depth]:
            msg = f"`{field_name}` does not match `values_shape` {shape}."
            raise ValueError(msg)
        for item in src:
            _walk(item, depth + 1)

    _walk(data, 0)
    return has_other or len(leaf_kinds) > 1


def _validate_payload_axes(
    payload: Any,
    *,
    expected_ndim: int,
) -> tuple[tuple[str, ...], tuple[int, ...], str, tuple[str, ...], tuple[str, ...]]:
    parent_axes = tuple(payload.parent_axes)
    parent_shape = tuple(payload.parent_shape)
    if not parent_axes or len(parent_axes) != len(parent_shape):
        msg = (
            f"`parent_axes` ({parent_axes}) must be non-empty and match"
            f" `parent_shape` ({parent_shape}) length."
        )
        raise ValueError(msg)
    if any(isinstance(s, bool) or s < 0 for s in parent_shape):
        msg = f"`parent_shape` must contain non-negative integers, got {parent_shape}."
        raise ValueError(msg)

    ragged_axis = payload.ragged_axis
    logical_axes = tuple(payload.logical_axes)
    if len(logical_axes) != expected_ndim:
        msg = f"Expected `logical_axes` of length {expected_ndim}, got {logical_axes}."
        raise ValueError(msg)
    extra_axes = (
        tuple(payload.extra_axes)
        if payload.extra_axes is not None
        else tuple(ax for ax in logical_axes if ax not in parent_axes and ax != ragged_axis)
    )
    expected_axes = set(parent_axes) | {ragged_axis} | set(extra_axes)
    if (
        len(parent_axes) + 1 + len(extra_axes) != len(logical_axes)
        or len(expected_axes) != len(logical_axes)
        or set(logical_axes) != expected_axes
    ):
        msg = (
            f"`parent_axes` ({parent_axes}), `ragged_axis` ({ragged_axis!r}), and"
            f" `extra_axes` ({extra_axes}) must partition `logical_axes` ({logical_axes})."
        )
        raise ValueError(msg)
    r_pos = logical_axes.index(ragged_axis)
    if any(logical_axes.index(ax) > r_pos for ax in parent_axes):
        msg = f"`parent_axes` {parent_axes} must precede `ragged_axis` {ragged_axis!r}."
        raise ValueError(msg)
    return parent_axes, parent_shape, ragged_axis, logical_axes, extra_axes


def _validate_payload_shape_and_offsets(
    payload: Any,
    *,
    flat_ndim: int,
    parent_shape: tuple[int, ...],
) -> tuple[tuple[int, ...], list[int], np.dtype[Any] | None, tuple[int, ...] | None]:
    values_shape = tuple(payload.values_shape)
    if len(values_shape) != flat_ndim:
        msg = f"Expected `values_shape` of rank {flat_ndim}, got {values_shape}."
        raise ValueError(msg)
    if any(isinstance(s, bool) or s < 0 for s in values_shape):
        msg = f"`values_shape` must contain non-negative integers, got {values_shape}."
        raise ValueError(msg)

    raw_offsets = payload.offsets
    n_parents = prod(parent_shape)
    if len(raw_offsets) != n_parents + 1 or raw_offsets[0] != 0:
        msg = (
            f"`offsets` must have length {n_parents + 1} starting at 0,"
            f" got length {len(raw_offsets)}."
        )
        raise ValueError(msg)
    if any(b < a for a, b in itertools.pairwise(raw_offsets)):
        msg = "`offsets` must be monotonically non-decreasing."
        raise ValueError(msg)
    if raw_offsets[-1] != values_shape[0]:
        msg = f"`offsets[-1]` ({raw_offsets[-1]}) must match `values_shape[0]` ({values_shape[0]})."
        raise ValueError(msg)

    computed_parents: tuple[int, ...] | None = None
    if payload.computed_parents is not None:
        raw_computed = tuple(payload.computed_parents)
        if any(isinstance(p, bool) or not (0 <= p < n_parents) for p in raw_computed):
            msg = f"`computed_parents` entries must be integers in [0, {n_parents})."
            raise ValueError(msg)
        if any(b <= a for a, b in itertools.pairwise(raw_computed)):
            msg = "`computed_parents` must be strictly increasing without duplicates."
            raise ValueError(msg)
        computed_parents = raw_computed

    dtype: np.dtype[Any] | None = None
    if payload.dtype is not None:
        try:
            dtype = np.dtype(payload.dtype)
        except (TypeError, ValueError, OverflowError) as e:
            msg = f"Invalid `dtype` {payload.dtype!r}."
            raise ValueError(msg) from e
        if dtype.subdtype is not None or dtype.names is not None or dtype.kind == "V":
            msg = f"Unsupported structured, subarray, or void `dtype` {payload.dtype!r}."
            raise ValueError(msg)
    return values_shape, raw_offsets, dtype, computed_parents


def _ragged_array_from_payload(payload: Any, *, expected_ndim: int) -> RaggedArray:
    from pipefunc.map._ragged import RaggedArray, RaggedLayout

    parent_axes, parent_shape, ragged_axis, logical_axes, extra_axes = _validate_payload_axes(
        payload,
        expected_ndim=expected_ndim,
    )
    values_shape, raw_offsets, dtype, computed_parents = _validate_payload_shape_and_offsets(
        payload,
        flat_ndim=1 + len(extra_axes),
        parent_shape=parent_shape,
    )
    is_heterogeneous = _validate_nested_values(
        payload.values,
        values_shape,
        field_name="values",
    )
    if payload.mask is not None:
        _validate_nested_values(
            payload.mask,
            values_shape,
            field_name="mask",
            require_bool=True,
        )

    target_dtype: Any = (
        str
        if dtype is not None and dtype.kind == "U"
        else bytes
        if dtype is not None and dtype.kind == "S"
        else dtype
    )
    if dtype == np.dtype(object) or (dtype is None and is_heterogeneous):
        flat_data: np.ndarray = _pack_object_array(payload.values, values_shape)
    elif 0 in values_shape:
        flat_data = np.empty(
            values_shape,
            dtype=target_dtype if target_dtype is not None else float,
        )
    else:
        flat_data = np.asarray(payload.values, dtype=target_dtype)
        if flat_data.shape != values_shape:
            msg = f"`values` shape {flat_data.shape} does not match `values_shape` {values_shape}."
            raise ValueError(msg)
    if payload.mask is not None:
        mask_arr = (
            np.empty(values_shape, dtype=bool)
            if 0 in values_shape
            else np.asarray(payload.mask, dtype=bool)
        )
        flat_data = np.ma.MaskedArray(flat_data, mask=mask_arr)

    layout = RaggedLayout(
        parent_axes=parent_axes,
        parent_shape=parent_shape,
        ragged_axis=ragged_axis,
        offsets=np.asarray(raw_offsets, dtype=np.int64),
        computed_parents=computed_parents,
    )
    return RaggedArray(
        flat_data,
        layout,
        logical_axes=logical_axes,
        extra_axes=extra_axes,
    )


def _ragged_type_annotation(
    parameter_name: str,
    list_type: Any,
    *,
    expected_ndim: int,
    has_static_extra: bool,
) -> Any:
    from pydantic import AfterValidator, create_model
    from pydantic.functional_serializers import PlainSerializer
    from pydantic.json_schema import SkipJsonSchema

    from pipefunc.map._ragged import RaggedArray

    payload_model = create_model(
        f"RaggedArrayPayload_{parameter_name}",
        values=(Any, ...),
        values_shape=(tuple[int, ...], ...),
        offsets=(list[int], ...),
        parent_shape=(tuple[int, ...], ...),
        parent_axes=(tuple[str, ...], ...),
        ragged_axis=(str, ...),
        logical_axes=(tuple[str, ...], ...),
        extra_axes=(tuple[str, ...] | None, None),
        dtype=(str | None, None),
        mask=(Any | None, None),
        computed_parents=(tuple[int, ...] | None, None),
    )

    def _serialize_ragged(x: Any) -> Any:
        if isinstance(x, RaggedArray):
            if (
                has_static_extra
                or x.extra_axes
                or isinstance(x.flat_data, np.ma.MaskedArray)
                or x.layout.computed_parents is not None
            ):
                if isinstance(x.flat_data, np.ma.MaskedArray):
                    values = np.ma.getdata(x.flat_data).tolist()
                    mask = np.ma.getmaskarray(x.flat_data).tolist()
                else:
                    values = x.flat_data.tolist()
                    mask = None
                return payload_model(
                    values=values,
                    values_shape=x.flat_data.shape,
                    offsets=x.layout.offsets.tolist(),
                    parent_shape=x.parent_shape,
                    parent_axes=x.parent_axes,
                    ragged_axis=x.ragged_axis,
                    logical_axes=x.logical_axes,
                    extra_axes=x.extra_axes,
                    dtype=str(x.flat_data.dtype),
                    mask=mask,
                    computed_parents=x.layout.computed_parents,
                )
            return x.to_list()
        return x

    def _validate_ragged(x: Any) -> Any:
        if isinstance(x, payload_model):
            return _ragged_array_from_payload(x, expected_ndim=expected_ndim)
        return x

    if has_static_extra:
        return Annotated[
            SkipJsonSchema[RaggedArray] | payload_model,
            AfterValidator(_validate_ragged),
            PlainSerializer(_serialize_ragged, return_type=payload_model, when_used="json"),
        ]
    return Annotated[
        SkipJsonSchema[RaggedArray] | payload_model | list_type,
        AfterValidator(_validate_ragged),
        PlainSerializer(
            _serialize_ragged,
            return_type=payload_model | list_type,
            when_used="json",
        ),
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
    if array_spec.ragged_axes:
        from pipefunc.map._mapspec import analyze_ragged_mapspecs

        meta_map = analyze_ragged_mapspecs(mapspecs) if ragged_meta is None else ragged_meta
        meta = meta_map.get(parameter_name)
        has_static_extra = meta is not None and bool(meta.extra_axes)
        list_type = None if has_static_extra else _nested_list_type(ndim, type_annotation)
        return _ragged_type_annotation(
            parameter_name,
            list_type,
            expected_ndim=ndim,
            has_static_extra=has_static_extra,
        )
    list_type = _nested_list_type(ndim, type_annotation)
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
