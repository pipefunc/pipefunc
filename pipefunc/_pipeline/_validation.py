from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import networkx as nx

from pipefunc._pipefunc import PipeFunc
from pipefunc._utils import at_least_tuple, is_equal
from pipefunc.typing import (
    Array,
    NoAnnotation,
    Unresolvable,
    is_object_array_type,
    is_type_compatible,
)

if TYPE_CHECKING:
    from pipefunc.map._ragged import RaggedInfo

    from ._types import OUTPUT_TYPE


def validate_consistent_defaults(
    functions: list[PipeFunc],
    output_to_func: dict[OUTPUT_TYPE, PipeFunc],
) -> None:
    """Check that the default values for shared arguments are consistent."""
    arg_defaults = {}
    for f in functions:
        for arg, default_value in f.defaults.items():
            if arg in f._bound or arg in output_to_func:
                continue
            if arg not in arg_defaults:
                arg_defaults[arg] = default_value
            else:
                try:
                    if is_equal(default_value, arg_defaults[arg], on_error="raise"):
                        continue
                except Exception as e:  # noqa: BLE001
                    msg = (
                        f"Could not compare default values for argument '{arg}' due to: {e!r}."
                        " This might result in inconsistent default values if different values are"
                        " provided for this argument in different functions."
                        " pipefunc cannot guarantee this consistency. This may lead to unexpected"
                        " behavior, as one of the default values will be chosen arbitrarily during"
                        " execution."
                    )
                    warnings.warn(msg, UserWarning, stacklevel=2)
                    continue

                msg = (
                    f"Inconsistent default values for argument '{arg}' in"
                    " functions. Please make sure the shared input arguments have"
                    " the same default value or are set only for one function."
                )
                raise ValueError(msg)


def validate_consistent_type_annotations(graph: nx.DiGraph) -> None:
    """Check that the type annotations for shared arguments are consistent."""
    for node in graph.nodes:
        if not isinstance(node, PipeFunc):
            continue
        deps = nx.descendants_at_distance(graph, node, 1)
        output_types = node.output_annotation
        for dep in deps:
            assert isinstance(dep, PipeFunc)
            for parameter_name, input_type in dep.parameter_annotations.items():
                if parameter_name not in output_types:
                    continue
                if _mapspec_is_generated(node, dep):
                    # NOTE: We cannot check the type-hints for auto-generated MapSpecs
                    continue
                if _mapspec_with_internal_shape(node, parameter_name):
                    # NOTE: We cannot verify the type hints because the output
                    # might be any iterable instead of an Array as returned by
                    # a map operation.
                    continue
                if (
                    node.mapspec is not None
                    and node.mapspec.ragged_group is not None
                    and _is_whole_ragged_consumer(node, dep, parameter_name)
                ):
                    continue
                output_type = output_types[parameter_name]
                if (
                    _axis_is_reduced(node, dep, parameter_name)
                    and not is_object_array_type(output_type)
                    and not isinstance(output_type, Unresolvable)
                    and output_type is not NoAnnotation
                ):
                    output_type = Array[output_type]  # type: ignore[valid-type]
                if not is_type_compatible(output_type, input_type):
                    msg = (
                        f"Inconsistent type annotations for:"
                        f"\n  - Argument `{parameter_name}`"
                        f"\n  - Function `{node.__name__}(...)` returns:\n      `{output_type}`."
                        f"\n  - Function `{dep.__name__}(...)` expects:\n      `{input_type}`."
                        "\nPlease make sure the shared input arguments have the same type."
                        "\nNote that the output type displayed above might be wrapped in"
                        " `pipefunc.typing.Array` if using `MapSpec`s."
                        " Disable this check by setting `validate_type_annotations=False`."
                    )
                    raise TypeError(msg)


def validate_scopes(functions: list[PipeFunc], new_scope: str | None = None) -> None:
    all_scopes = {scope for f in functions for scope in f.parameter_scopes}
    if new_scope is not None:
        all_scopes.add(new_scope)
    all_parameters = {p for f in functions for p in f.parameters + at_least_tuple(f.output_name)}
    if overlap := all_scopes & all_parameters:
        overlap_str = ", ".join(overlap)
        msg = f"Scope(s) `{overlap_str}` are used as both parameter and scope."
        raise ValueError(msg)


def _axis_is_reduced(f_out: PipeFunc, f_in: PipeFunc, parameter_name: str) -> bool:
    """Whether the output was the result of a map, and the input takes the entire result."""
    output_mapspec_names = f_out.mapspec.output_names if f_out.mapspec else ()
    input_mapspec_names = f_in.mapspec.input_names if f_in.mapspec else ()
    if f_in.mapspec:
        input_spec_axes = next(
            (s.axes for s in f_in.mapspec.inputs if s.name == parameter_name),
            None,
        )
    else:
        input_spec_axes = None
    return parameter_name in output_mapspec_names and (
        parameter_name not in input_mapspec_names
        or (input_spec_axes is not None and None in input_spec_axes)
    )


def _mapspec_is_generated(f_out: PipeFunc, f_in: PipeFunc) -> bool:
    if f_out.mapspec is None or f_in.mapspec is None:
        return False
    return f_out.mapspec._is_generated or f_in.mapspec._is_generated


def _mapspec_with_internal_shape(f_out: PipeFunc, parameter_name: str) -> bool:
    """Whether the output was not from a map operation but returned an array with internal shape."""
    if f_out.mapspec is None or parameter_name not in f_out.mapspec.output_names:
        return False
    output_spec = next(s for s in f_out.mapspec.outputs if s.name == parameter_name)
    all_inputs_in_outputs = f_out.mapspec.input_indices.issuperset(output_spec.indices)
    return not all_inputs_in_outputs


def validate_unique_output_names(
    output_name: OUTPUT_TYPE,
    output_to_func: dict[OUTPUT_TYPE, PipeFunc],
) -> None:
    for name in at_least_tuple(output_name):
        for other, func in output_to_func.items():
            if name in at_least_tuple(other):
                msg = f"The function with output name `{name!r}` already exists in the pipeline (`{func}`)."
                raise ValueError(msg)


def _is_whole_ragged_consumer(f_out: PipeFunc, f_in: PipeFunc, parameter_name: str) -> bool:
    assert f_out.mapspec is not None
    spec = next(s for s in f_out.mapspec.outputs if s.name == parameter_name)
    return spec.ragged_axis is not None and (
        f_in.mapspec is None or parameter_name not in f_in.mapspec.input_names
    )


def validate_ragged_mapspecs(functions: list[PipeFunc]) -> None:
    """Validate pipeline-level rules (P1-P6) for ragged arrays."""
    from pipefunc.map._ragged import ragged_info

    info = ragged_info([f.mapspec for f in functions if f.mapspec is not None])
    output_to_func = {name: f for f in functions for name in at_least_tuple(f.output_name)}
    for f in functions:
        if f.mapspec is not None:
            _validate_ragged_func(f, info, output_to_func)


def _validate_ragged_func(
    f: PipeFunc,
    info: dict[str, RaggedInfo],
    output_to_func: dict[OUTPUT_TYPE, PipeFunc],
) -> None:
    assert f.mapspec is not None
    if (
        f.resources_scope == "map"
        and callable(f.resources)
        and any(p in info and p not in f._bound for p in f.parameters)
    ):
        msg = (
            f"Callable map-scope `resources` is not supported on `{f.__name__}` with ragged inputs."
        )
        raise NotImplementedError(msg)
    if f.internal_shape is not None and any(o.ragged_axis is not None for o in f.mapspec.outputs):
        msg = f"`internal_shape` is not supported on ragged function `{f.__name__}`."
        raise ValueError(msg)
    has_starred = any(s.ragged_axis is not None for s in f.mapspec.inputs)
    for spec in f.mapspec.inputs:
        if spec.ragged_axis is not None:
            if (src := output_to_func.get(spec.name)) is not None:
                if src.mapspec is None:
                    msg = f"Ragged input `{spec.name}` comes from non-mapspec function `{src.__name__}`."
                    raise ValueError(msg)
                src_out = next(o for o in src.mapspec.outputs if o.name == spec.name)
                if src_out.ragged_axis is None:
                    msg = (
                        f"Ragged input `{spec.name}` comes from non-ragged output "
                        f"`{src_out}` of `{src.__name__}`."
                    )
                    raise ValueError(msg)
        elif spec.name in info:
            if has_starred:
                msg = f"`{f.__name__}` cannot combine a ragged mapped input with reduced `{spec}`."
                raise NotImplementedError(msg)
            if any(a is None for a in spec.axes[: info[spec.name].n_parents]):
                msg = (
                    f"Partial parent slice `{spec}` on ragged array `{spec.name}` is not supported."
                )
                raise NotImplementedError(msg)
