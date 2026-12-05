# This file is part of the pipefunc package.
# Originally, it is based on code from the `aiida-dynamic-workflows` package.
# Its license can be found in the LICENSE file in this folder.
# See `git diff 98a1736 pipefunc/map/_mapspec.py` for the changes made.

from __future__ import annotations

import functools
import itertools
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from collections.abc import Set as AbstractSet

    from ._ragged import RaggedArray
    from ._types import ShapeDict, ShapeTuple


def shape_to_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Compute strides for a multidimensional array given its shape.

    Parameters
    ----------
    shape
        The dimensions of the array.

    Returns
    -------
        The strides for each dimension, where each stride is the product of
        subsequent dimension sizes.

    """
    strides = []
    for i in range(len(shape)):
        product = 1
        for j in range(i + 1, len(shape)):
            product *= shape[j]
        strides.append(product)
    return tuple(strides)


@dataclass(frozen=True, slots=True)
class ArraySpec:
    """Specification for a named array, with some axes indexed by named indices."""

    name: str
    axes: tuple[str | None, ...]
    ragged_axes: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if "." in self.name:
            scope, name = self.name.split(".", 1)
            if not (scope.isidentifier() and name.isidentifier()):
                msg = (
                    f"Array name '{self.name}' is not a valid Python identifier."
                    " Both the scope and parameter name must be valid identifiers."
                )
                raise ValueError(msg)
        elif not self.name.isidentifier():
            msg = f"Array name '{self.name}' is not a valid Python identifier"
            raise ValueError(msg)
        for i in self.axes:
            if not (i is None or i.isidentifier()):
                msg = f"Index name '{i}' is not a valid Python identifier."
                raise ValueError(msg)
        if self.ragged_axes:
            if not isinstance(self.ragged_axes, frozenset):
                object.__setattr__(self, "ragged_axes", frozenset(self.ragged_axes))
            for ax in self.ragged_axes:
                if ax not in self.axes:
                    msg = f"Ragged axis '{ax}' is not present in axes {self.axes} of `{self.name}`."
                    raise ValueError(msg)
            if len(self.ragged_axes) > 1:
                msg = (
                    f"Only one ragged axis per array is supported in `{self}`,"
                    f" got {sorted(self.ragged_axes)}."
                )
                raise ValueError(msg)
            min_ragged_rank = 2
            if len(self.axes) < min_ragged_rank:
                msg = f"Ragged array `{self}` requires at least one regular parent axis."
                raise ValueError(msg)

    def __str__(self) -> str:
        indices = (
            ":" if x is None else (f"{x}*" if x in self.ragged_axes else x) for x in self.axes
        )
        return f"{self.name}[{', '.join(indices)}]"

    @property
    def indices(self) -> tuple[str, ...]:
        """Return the names of the indices for this array spec."""
        return tuple(x for x in self.axes if x is not None)

    @property
    def has_ragged(self) -> bool:
        """Whether this array spec contains a ragged axis."""
        return bool(self.ragged_axes)

    @property
    def ragged_axis(self) -> str | None:
        """Return the single ragged axis name, or ``None`` if regular."""
        return next(iter(self.ragged_axes), None)

    @property
    def rank(self) -> int:
        """Return the rank of this array spec."""
        return len(self.axes)

    def validate(self, shape: ShapeTuple) -> None:
        """Raise an exception if 'shape' is not compatible with this array spec."""
        if len(shape) != self.rank:
            msg = (
                f"Expecting array of rank {self.rank}, but got array of shape {shape} for `{self}`."
            )
            raise ValueError(msg)

    def add_axes(self, *axis: str | None, insert_at: int | None = None) -> ArraySpec:
        """Return a new ArraySpec with additional axes."""
        # check for no duplicate axes
        if any(ax in self.axes for ax in axis if ax is not None):
            msg = f"Duplicate axes are not allowed: {axis}"
            raise ValueError(msg)
        if insert_at is None and self.ragged_axes:
            assert self.ragged_axis is not None
            insert_at = self.axes.index(self.ragged_axis)
        if insert_at is None:
            new_axes = self.axes + axis
        else:
            new_axes = (*self.axes[:insert_at], *axis, *self.axes[insert_at:])
        return ArraySpec(self.name, new_axes, self.ragged_axes)

    def rename_axes(self, renames: dict[str, str]) -> ArraySpec:
        """Return a new ArraySpec with renamed axes.

        Parameters
        ----------
        renames
            Dictionary mapping old axis names to new axis names.

        Returns
        -------
            A new ArraySpec with renamed axes.

        Examples
        --------
        >>> spec = ArraySpec("a", ("i", "j"))
        >>> renamed = spec.rename_axes({"i": "x", "j": "y"})
        >>> renamed.axes
        ('x', 'y')

        """
        new_axes = tuple(renames.get(ax, ax) if ax is not None else ax for ax in self.axes)
        new_ragged = frozenset(renames.get(ax, ax) for ax in self.ragged_axes)
        return ArraySpec(self.name, new_axes, new_ragged)


@dataclass(frozen=True)
class MapSpec:
    """Specification for how to map input axes to output axes.

    Examples
    --------
    >>> mapped = MapSpec.from_string("a[i, j], b[i, j], c[k] -> q[i, j, k]")
    >>> partial_reduction = MapSpec.from_string("a[i, :], b[:, k] -> q[i, k]")

    """

    inputs: tuple[ArraySpec, ...]
    outputs: tuple[ArraySpec, ...]
    _is_generated: bool = False

    def __post_init__(self) -> None:
        if any(x is None for o in self.outputs for x in o.axes):
            msg = "Output array must have all axes indexed (no ':')."
            raise ValueError(msg)

        input_ragged: frozenset[str] = frozenset().union(*(x.ragged_axes for x in self.inputs))
        output_ragged: frozenset[str] = frozenset().union(*(x.ragged_axes for x in self.outputs))
        all_ragged = input_ragged | output_ragged
        if len(all_ragged) > 1:
            msg = (
                f"At most one distinct ragged axis is allowed per MapSpec,"
                f" got {sorted(all_ragged)} in `{self}`."
            )
            raise ValueError(msg)

        input_indices: set[str] = {index for x in self.inputs for index in x.indices}
        if not all_ragged:
            if not all(x.indices == self.outputs[0].indices for x in self.outputs[1:]):
                msg = "All output arrays must have identical indices."
                raise ValueError(msg)
            output_indices = set(self.outputs[0].indices)
            if unused_indices := input_indices - output_indices:
                msg = (
                    f"Input arrays have indices that do not appear in the output: {unused_indices}"
                )
                raise ValueError(msg)
            return

        r = next(iter(all_ragged))
        if r in input_ragged:
            _validate_ragged_consumer_mapspec(self, r, input_indices)
        else:
            _validate_ragged_producer_mapspec(self, r, input_indices)

    @property
    def _primary_output(self) -> ArraySpec:
        return next((o for o in self.outputs if o.ragged_axes), self.outputs[0])

    @property
    def input_names(self) -> tuple[str, ...]:
        """Return the parameter names of this mapspec."""
        return tuple(x.name for x in self.inputs)

    @property
    def output_names(self) -> tuple[str, ...]:
        """Return the names of the output arrays."""
        return tuple(x.name for x in self.outputs)

    @property
    def output_indices(self) -> tuple[str, ...]:
        """Return the index names of the output array."""
        return self._primary_output.indices

    @property
    def input_ragged_axes(self) -> frozenset[str]:
        """Ragged axes present on any input array spec."""
        return frozenset().union(*(x.ragged_axes for x in self.inputs))

    @property
    def output_ragged_axes(self) -> frozenset[str]:
        """Ragged axes present on any output array spec."""
        return frozenset().union(*(x.ragged_axes for x in self.outputs))

    @property
    def has_ragged(self) -> bool:
        """Whether any input or output array spec has a ragged axis."""
        return bool(self.input_ragged_axes or self.output_ragged_axes)

    @property
    def ragged_axis(self) -> str | None:
        """Return the unique ragged axis in this MapSpec, or ``None``."""
        all_ragged = self.input_ragged_axes | self.output_ragged_axes
        return next(iter(all_ragged), None)

    @property
    def is_ragged_producer(self) -> bool:
        """Whether this MapSpec introduces a new ragged axis on its output(s)."""
        return bool(self.output_ragged_axes - self.input_ragged_axes)

    @property
    def is_ragged_consumer(self) -> bool:
        """Whether this MapSpec maps element-wise over an input ragged axis."""
        return bool(self.input_ragged_axes)

    @property
    def ragged_output_names(self) -> tuple[str, ...]:
        """Names of outputs that have a ragged axis."""
        return tuple(o.name for o in self.outputs if o.ragged_axes)

    @property
    def regular_output_names(self) -> tuple[str, ...]:
        """Names of outputs that do not have a ragged axis."""
        return tuple(o.name for o in self.outputs if not o.ragged_axes)

    def output_spec(self, name: str) -> ArraySpec:
        """Return the ``ArraySpec`` for a given output name."""
        for o in self.outputs:
            if o.name == name:
                return o
        msg = f"Output '{name}' not found in MapSpec `{self}`."
        raise KeyError(msg)

    @functools.cached_property
    def external_indices(self) -> tuple[str, ...]:
        """Output indices that are shared with the input indices."""
        return tuple(n for n in self.output_indices if n in self.input_indices)

    @property
    def input_indices(self) -> set[str]:
        """Return the index names of the input arrays."""
        return {index for x in self.inputs for index in x.indices}

    def shape(
        self,
        input_shapes: ShapeDict,
        internal_shapes: ShapeDict | None = None,
    ) -> tuple[ShapeTuple, tuple[bool, ...]]:
        """Return the shape of the output of this MapSpec.

        Parameters
        ----------
        input_shapes
            Shapes of the inputs, keyed by name.
        internal_shapes
            Shapes of the outputs, keyed by name. Provide this only if the output
            has an axis not shared with any input.

        """
        input_names = set(self.input_names)
        _validate_shapes(input_names, input_shapes, self.inputs, internal_shapes, self.output_names)

        internal_shapes = internal_shapes or {}
        shape: list[int | Literal["?"]] = []
        mask = []
        internal_shape_index = 0
        output = self.outputs[0]  # All outputs have the same shape
        for index in output.axes:
            assert isinstance(index, str)
            relevant_arrays = [x for x in self.inputs if index in x.indices]
            if relevant_arrays:
                dim = _get_common_dim(relevant_arrays, index, input_shapes)
                shape.append(dim)
                mask.append(True)
            else:
                dim = _get_output_dim(output, internal_shapes, internal_shape_index)
                shape.append(dim)
                mask.append(False)
                internal_shape_index += 1
        return tuple(shape), tuple(mask)

    def output_key(self, shape: tuple[int, ...], linear_index: int) -> tuple[int, ...]:
        """Return a key used for indexing the output of this map.

        Parameters
        ----------
        shape
            The shape of the map output.
        linear_index
            The index of the element for which to return the key.

        Examples
        --------
        >>> spec = MapSpec.from_string("x[i, j], y[j, :, k] -> z[i, j, k]")
        >>> spec.output_key((5, 2, 3), 23)
        (3, 1, 2)

        """
        if len(shape) != len(self.input_indices):
            msg = f"Expected a shape of length {len(self.input_indices)}, got {shape}"
            raise ValueError(msg)
        return _shape_to_key(shape, linear_index)

    def input_keys(
        self,
        shape: tuple[int, ...],
        linear_index: int,
    ) -> dict[str, tuple[slice | int, ...]]:
        """Return keys for indexing inputs of this map.

        Parameters
        ----------
        shape
            The shape of the map output.
        linear_index
            The index of the element for which to return the keys.

        Examples
        --------
        >>> spec = MapSpec("x[i, j], y[j, :, k] -> z[i, j, k]")
        >>> spec.input_keys((5, 2, 3), 23)
        {'x': (3, 1), 'y': (1, slice(None, None, None), 2)}

        """
        if len(shape) != len(self.external_indices):
            msg = f"Expected a shape of length {len(self.external_indices)}, got {shape}"
            raise ValueError(msg)
        key = _shape_to_key(shape, linear_index)
        ids = dict(zip(self.external_indices, key))
        return {
            x.name: tuple(slice(None) if ax is None else ids[ax] for ax in x.axes)
            for x in self.inputs
        }

    def __str__(self) -> str:
        inputs = ", ".join(map(str, self.inputs)) if self.inputs else "..."
        outputs = ", ".join(map(str, self.outputs))
        return f"{inputs} -> {outputs}"

    @classmethod
    def from_string(cls: type[MapSpec], expr: str) -> MapSpec:
        """Construct an MapSpec from a string."""
        try:
            in_, out_ = expr.split("->")
        except ValueError:
            msg = f"Expected expression of form 'a -> b', but got '{expr}''"
            raise ValueError(msg)  # noqa: B904

        inputs = _parse_indexed_arrays(in_)
        outputs = _parse_indexed_arrays(out_)

        return cls(inputs, outputs)

    def to_string(self) -> str:
        """Return a faithful representation of a MapSpec as a string."""
        return str(self)

    def add_axes(self, *axis: str | None) -> MapSpec:
        """Return a new MapSpec with additional axes."""
        inputs = tuple(x.add_axes(*axis) for x in self.inputs)
        outputs = tuple(x.add_axes(*axis) for x in self.outputs)
        return MapSpec(inputs, outputs)

    def rename(self, renames: dict[str, str]) -> MapSpec:
        """Return a new renamed MapSpec if any of the names are in 'renames'."""
        if not any(name in renames for name in self.input_names + self.output_names):
            return self

        def _rename(spec: ArraySpec) -> ArraySpec:
            return ArraySpec(renames.get(spec.name, spec.name), spec.axes, spec.ragged_axes)

        return MapSpec(tuple(map(_rename, self.inputs)), tuple(map(_rename, self.outputs)))

    def rename_axes(self, renames: dict[str, str]) -> MapSpec:
        """Return a new MapSpec with renamed axes.

        Parameters
        ----------
        renames
            Dictionary mapping old axis names to new axis names.

        Returns
        -------
            A new MapSpec with renamed axes applied to all inputs and outputs.

        Examples
        --------
        >>> spec = MapSpec.from_string("a[i, j], b[i, j] -> c[i, j]")
        >>> renamed = spec.rename_axes({"i": "x", "j": "y"})
        >>> str(renamed)
        'a[x, y], b[x, y] -> c[x, y]'

        """
        return MapSpec(
            tuple(spec.rename_axes(renames) for spec in self.inputs),
            tuple(spec.rename_axes(renames) for spec in self.outputs),
        )


def _shape_to_key(shape: tuple[int, ...], linear_index: int) -> tuple[int, ...]:
    # Could use np.unravel_index
    return tuple(
        (linear_index // stride) % dim for stride, dim in zip(shape_to_strides(shape), shape)
    )


def _check_ragged_preceded_by_parent(
    spec: ArraySpec,
    r: str,
    mapspec: MapSpec | None = None,
) -> int:
    r_pos = spec.axes.index(r)
    if r_pos == 0:
        ctx = f" of `{mapspec}`" if mapspec is not None else ""
        msg = f"Parent axis(es) must precede ragged axis '{r}*' in `{spec}`{ctx}."
        raise ValueError(msg)
    if not any(ax is not None for ax in spec.axes[:r_pos]):
        msg = (
            f"Column slicing across ragged axis '{r}*' or missing parent axis"
            f" before '{r}*' is not supported in `{spec}`."
        )
        raise ValueError(msg)
    return r_pos


def _check_no_parent_after_ragged(
    spec: ArraySpec,
    parent_axes: tuple[str, ...],
    r: str,
    mapspec: MapSpec,
) -> None:
    r_pos = spec.indices.index(r)
    after_r = tuple(p for p in parent_axes if p in spec.indices and spec.indices.index(p) > r_pos)
    if after_r:
        msg = (
            f"Parent axis(es) {after_r} cannot appear after ragged axis '{r}*'"
            f" in `{spec}` of `{mapspec}`."
        )
        raise ValueError(msg)


def _check_no_column_slicing(spec: ArraySpec, meta_entry: RaggedArrayMeta) -> None:
    for p_ax in meta_entry.parent_axes:
        if spec.axes[meta_entry.logical_axes.index(p_ax)] is None:
            msg = (
                f"Column slicing across ragged axis '{meta_entry.ragged_axis}*'"
                f" is not supported in `{spec}`."
            )
            raise ValueError(msg)


def _validate_ragged_consumer_mapspec(
    mapspec: MapSpec,
    r: str,
    input_indices: set[str],
) -> None:
    for x in mapspec.inputs:
        if r in x.indices and r not in x.ragged_axes:
            msg = (
                f"Axis '{r}' is ragged in `{mapspec}` and must be indexed as '{r}*' on input `{x}`."
            )
            raise ValueError(msg)
        if r in x.ragged_axes:
            _check_ragged_preceded_by_parent(x, r, mapspec)
    for o in mapspec.outputs:
        if r not in o.ragged_axes:
            msg = (
                f"Ragged input axis '{r}*' must also be marked ragged ('{r}*')"
                f" on output `{o}` in `{mapspec}`."
            )
            raise ValueError(msg)
        _check_ragged_preceded_by_parent(o, r, mapspec)
    first_out = mapspec.outputs[0]
    if not all(
        o.indices == first_out.indices and o.ragged_axes == first_out.ragged_axes
        for o in mapspec.outputs[1:]
    ):
        msg = "All output arrays must have identical indices."
        raise ValueError(msg)
    if unused_indices := input_indices - set(first_out.indices):
        msg = f"Input arrays have indices that do not appear in the output: {unused_indices}"
        raise ValueError(msg)


def _validate_ragged_producer_mapspec(
    mapspec: MapSpec,
    r: str,
    input_indices: set[str],
) -> None:
    if r in input_indices:
        msg = f"Ragged output axis '{r}*' cannot match regular input axis '{r}' in `{mapspec}`."
        raise ValueError(msg)
    if not input_indices:
        msg = f"Ragged producer `{mapspec}` requires at least one regular parent axis."
        raise ValueError(msg)
    ragged_outs = [o for o in mapspec.outputs if o.ragged_axes]
    regular_outs = [o for o in mapspec.outputs if not o.ragged_axes]
    primary = ragged_outs[0]
    if not all(
        o.indices == primary.indices and o.ragged_axes == primary.ragged_axes
        for o in ragged_outs[1:]
    ):
        msg = "All ragged output arrays must have identical indices."
        raise ValueError(msg)
    if extra_internal := set(primary.indices) - input_indices - {r}:
        msg = (
            f"Ragged producer `{mapspec}` cannot have extra internal axis(es)"
            f" {sorted(extra_internal)}."
        )
        raise ValueError(msg)
    parent_axes = tuple(ax for ax in primary.indices if ax != r)
    if not parent_axes:
        msg = f"Ragged producer `{mapspec}` requires at least one regular parent axis."
        raise ValueError(msg)
    _check_no_parent_after_ragged(primary, parent_axes, r, mapspec)
    for o in regular_outs:
        if o.indices != parent_axes:
            msg = (
                f"Regular output `{o}` of ragged producer `{mapspec}` must match"
                f" parent axes {parent_axes}."
            )
            raise ValueError(msg)
    if unused_indices := input_indices - set(primary.indices):
        msg = f"Input arrays have indices that do not appear in the output: {unused_indices}"
        raise ValueError(msg)


def _parse_index_string_with_ragged(
    index_string: str,
) -> tuple[tuple[str | None, ...], frozenset[str]]:
    axes: list[str | None] = []
    ragged: set[str] = set()
    for raw in index_string.split(","):
        idx = raw.strip()
        if idx == ":":
            axes.append(None)
        elif idx.endswith("*"):
            name = idx[:-1].strip()
            if not name.isidentifier():
                msg = f"Index name '{idx}' is not a valid Python identifier."
                raise ValueError(msg)
            if name in axes:
                msg = f"Duplicate ragged axis '{name}' in index list '{index_string}'."
                raise ValueError(msg)
            axes.append(name)
            ragged.add(name)
        else:
            if idx in ragged:
                msg = f"Duplicate ragged axis '{idx}' in index list '{index_string}'."
                raise ValueError(msg)
            axes.append(idx)
    return tuple(axes), frozenset(ragged)


def _parse_index_string(index_string: str) -> tuple[str | None, ...]:
    return _parse_index_string_with_ragged(index_string)[0]


def _parse_indexed_arrays(expr: str) -> tuple[ArraySpec, ...]:
    if expr.strip() == "...":
        return ()
    if "[" not in expr or "]" not in expr:
        msg = (
            f"Invalid expression '{expr.strip()}'. Expected an expression that includes "
            "array indices in square brackets. For example, 'a[i]' or 'b[i, j]'. "
            "Please check your syntax and try again."
        )
        raise ValueError(msg)
    array_pattern = r"(\w+(?:\.\w+)?\w*)\[(.+?)\]"
    specs: list[ArraySpec] = []
    for name, indices in re.findall(array_pattern, expr):
        axes, ragged = _parse_index_string_with_ragged(indices)
        specs.append(ArraySpec(name, axes, ragged))
    return tuple(specs)


# NOTE: This function is not used in the current implementation!
def array_mask(x: npt.NDArray | list) -> npt.NDArray[np.bool_]:
    """Return the mask applied to 'x', depending on its type.

    Parameters
    ----------
    x
        The input for which to create a mask. If 'x' has a 'mask' attribute, it is returned;
        otherwise, a mask of False values is created for the input.

    Returns
    -------
        A boolean array where each element is False, indicating no masking by default.

    Raises
    ------
    TypeError
        If 'x' is not a list or numpy.ndarray and does not have a 'mask' attribute.

    Examples
    --------
    >>> array_mask([1, 2, 3])
    array([False, False, False])

    >>> array_mask(np.array([1, 2, 3]))
    array([False, False, False])

    """
    if hasattr(x, "mask"):
        return x.mask
    if isinstance(x, list | range):
        return np.full((len(x),), fill_value=False)
    if isinstance(x, np.ndarray):
        return np.full(x.shape, fill_value=False)
    msg = f"No array mask defined for type {type(x)}"
    raise TypeError(msg)


def array_shape(x: npt.NDArray | list, key: str = "?") -> tuple[int, ...]:
    """Return the shape of 'x'.

    Parameters
    ----------
    x
        The input for which to determine the shape. If 'x' has a 'shape' attribute, it is returned;
        otherwise, the length of 'x' is returned if 'x' is a list.
    key
        The key for which to determine the shape. Only used in error messages.

    Raises
    ------
    TypeError
        If 'x' is not a list or numpy.ndarray and does not have a 'shape' attribute.

    Returns
    -------
        The shape of 'x' as a tuple of integers.

    """
    if hasattr(x, "shape"):
        return tuple(map(int, x.shape))
    if isinstance(x, list | range):
        return (len(x),)
    msg = f"No array shape defined for `{key}` of type {type(x)}"
    raise TypeError(msg)


def validate_consistent_axes(mapspecs: list[MapSpec]) -> None:
    """Raise an exception if the axes of the mapspecs are inconsistent."""
    indices: dict[str, set[ArraySpec]] = defaultdict(set)
    for mapspec in mapspecs:
        for spec in mapspec.inputs:
            indices[spec.name].add(spec)
        for spec in mapspec.outputs:
            indices[spec.name].add(spec)

    for name, specs in indices.items():
        specs_str = ", ".join(str(spec) for spec in specs)
        lengths = {len(spec.axes) for spec in specs}
        if len(lengths) > 1:
            msg = (
                f"MapSpec axes for `{name}` are inconsistent: {specs_str}."
                " All axes should have the same length."
            )
            raise ValueError(msg)
        axes: dict[int, str] = {}
        for spec in specs:
            for i, axis in enumerate(spec.axes):
                if axis is not None:
                    if i in axes and axes[i] != axis:
                        msg = (
                            f"MapSpec axes for `{name}` are inconsistent: {specs_str}."
                            " All axes should have the same name at the same index."
                        )
                        raise ValueError(msg)
                    axes[i] = axis


def mapspec_dimensions(mapspecs: list[MapSpec]) -> dict[str, int]:
    """Return the number of dimensions for each array parameter in the pipeline."""
    return {
        arrayspec.name: len(arrayspec.axes)
        for mapspec in mapspecs
        for arrayspec in itertools.chain(mapspec.inputs, mapspec.outputs)
    }


def _mapspec_axes_positional(mapspecs: Sequence[MapSpec]) -> dict[str, tuple[str | None, ...]]:
    """Return positional axes (with ``None`` for sliced-only dimensions) per array."""
    ndims: dict[str, int] = {}
    axes = _named_axes_by_position(mapspecs)
    for mapspec in mapspecs:
        for arrayspec in itertools.chain(mapspec.inputs, mapspec.outputs):
            ndims[arrayspec.name] = len(arrayspec.axes)
    return {name: tuple(axes[name].get(i) for i in range(ndim)) for name, ndim in ndims.items()}


def mapspec_axes(mapspecs: list[MapSpec]) -> dict[str, tuple[str, ...]]:
    """Return the axes for each array parameter in the pipeline."""
    axes = _named_axes_by_position(mapspecs)
    return {name: tuple(dct[i] for i in sorted(dct)) for name, dct in axes.items()}


def _validate_shapes(
    input_names: set[str],
    input_shapes: ShapeDict,
    inputs: tuple[ArraySpec, ...],
    internal_shapes: ShapeDict | None,
    output_names: tuple[str, ...],
) -> None:
    if extra_names := input_shapes.keys() - input_names:
        msg = f"Got extra array(s) {extra_names} that are not accepted by this map."
        raise ValueError(msg)
    if missing_names := input_names - input_shapes.keys():
        msg = f"Inputs expected by this map were not provided: {missing_names}"
        raise ValueError(msg)
    for x in inputs:
        x.validate(input_shapes[x.name])
    if internal_shapes:
        for output_name in internal_shapes:
            if output_name not in output_names:
                msg = f"Internal shape of `{output_name}` is not accepted by this map."
                raise ValueError(msg)


def _get_common_dim(
    arrays: list[ArraySpec],
    index: str,
    input_shapes: Mapping[str, ShapeTuple],
) -> int | Literal["?"]:
    def _get_dim(array: ArraySpec, index: str) -> int | Literal["?"]:
        axis = array.axes.index(index)
        return input_shapes[array.name][axis]

    dims = [dim for x in arrays if (dim := _get_dim(x, index)) != "?"]
    if not dims:
        return "?"
    dim, *rest = dims
    if any(dim != x for x in rest):
        arrs = ", ".join(x.name for x in arrays)
        msg = f"Dimension mismatch for arrays `{arrs}` along `{index}` axis."
        raise ValueError(msg)
    return dim


def _get_output_dim(
    output: ArraySpec,
    internal_shapes: ShapeDict,
    internal_shape_index: int,
) -> int | Literal["?"]:
    if output.name in internal_shapes:
        if internal_shape_index >= len(internal_shapes[output.name]):
            msg = f"Internal shape for '{output.name}' is too short."
            raise ValueError(msg)
        dim = internal_shapes[output.name][internal_shape_index]
        if not (isinstance(dim, int) or dim == "?"):
            msg = f"Internal shape for '{output.name}' must be a tuple of integers or '?'."
            raise TypeError(msg)
        return dim
    # Infer that the dimension is unknown
    return "?"


def _trace_dependencies(
    output_name: str,
    mapspec_mapping: dict[str, MapSpec],
) -> dict[str, tuple[str, ...]]:
    dependencies: defaultdict[str, set[str]] = defaultdict(set)
    mapspec = mapspec_mapping[output_name]
    for input_spec in mapspec.inputs:
        for axis in input_spec.axes:
            if axis is not None:
                if input_spec.name in mapspec_mapping:
                    nested_dependencies = _trace_dependencies(input_spec.name, mapspec_mapping)
                    if axis in nested_dependencies:
                        dependencies[axis].update(nested_dependencies[axis])
                else:
                    dependencies[axis].add(input_spec.name)
    return {axis: tuple(sorted(inputs)) for axis, inputs in dependencies.items()}


def trace_dependencies(mapspecs: list[MapSpec]) -> dict[str, dict[str, tuple[str, ...]]]:
    mapspec_mapping = {
        output_name: mapspec
        for mapspec in mapspecs
        for output_name in mapspec.output_names
        if mapspec.inputs
    }

    # Go from {output: {axis: list[input]}} to {output: {input: set[axis]}}
    deps = {name: _trace_dependencies(name, mapspec_mapping) for name in mapspec_mapping}
    reordered: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for output_name, dct in deps.items():
        for index, input_names in dct.items():
            for input_name in input_names:
                reordered[output_name][input_name].add(index)

    axes = mapspec_axes(mapspecs)

    def order_like_mapspec_axes(name: str, axes_set: set[str]) -> tuple[str, ...]:
        return tuple(i for i in axes[name] if i in axes_set)

    return {
        output_name: {name: order_like_mapspec_axes(name, axs) for name, axs in dct.items()}
        for output_name, dct in reordered.items()
    }


@dataclass(frozen=True, slots=True)
class RaggedArrayMeta:
    """Static axis metadata for a ragged array derived from pipeline MapSpecs."""

    name: str
    parent_axes: tuple[str, ...]
    ragged_axis: str
    extra_external_axes: tuple[str, ...]
    internal_axes: tuple[str, ...]
    logical_axes: tuple[str, ...]

    @property
    def extra_axes(self) -> tuple[str, ...]:
        """All non-parent, non-ragged axes stored after flat CSR dimension 0."""
        return self.extra_external_axes + self.internal_axes


def _collect_ragged_producer_meta(
    mapspecs: Sequence[MapSpec],
    internal_shapes: Mapping[str, Any] | None,
    meta: dict[str, RaggedArrayMeta],
) -> None:
    for ms in mapspecs:
        if not ms.is_ragged_producer:
            continue
        r = ms.ragged_axis
        assert r is not None
        for o in ms.outputs:
            if not o.ragged_axes:
                continue
            if internal_shapes and o.name in internal_shapes:
                msg = (
                    f"`internal_shape` cannot be specified for ragged producer output"
                    f" '{o.name}' in `{ms}`."
                )
                raise ValueError(msg)
            parent_axes = tuple(ax for ax in o.indices if ax != r)
            meta[o.name] = RaggedArrayMeta(
                name=o.name,
                parent_axes=parent_axes,
                ragged_axis=r,
                extra_external_axes=(),
                internal_axes=(),
                logical_axes=o.indices,
            )


def _infer_runtime_root_logical_axes(
    name: str,
    ra: RaggedArray,
    specs: Sequence[ArraySpec],
    ra_r_pos: int,
) -> tuple[str, ...]:
    pos_names: dict[int, str] = {}
    for spec in specs:
        if len(spec.axes) != ra.ndim:
            msg = (
                f"Ragged input '{name}' has rank {ra.ndim}, but `{spec}` expects rank"
                f" {len(spec.axes)}."
            )
            raise ValueError(msg)
        if spec.has_ragged:
            assert spec.ragged_axis is not None
            spec_r_pos = spec.axes.index(spec.ragged_axis)
            if spec_r_pos != ra_r_pos:
                msg = (
                    f"Ragged input '{name}' has ragged axis at dimension {ra_r_pos},"
                    f" but `{spec}` marks dimension {spec_r_pos} as ragged."
                )
                raise ValueError(msg)
        pos_names.update({idx: ax for idx, ax in enumerate(spec.axes) if ax is not None})
    used = set(pos_names.values())
    logical_list: list[str] = []
    for idx in range(ra.ndim):
        if idx in pos_names:
            logical_list.append(pos_names[idx])
            continue
        candidate = ra.logical_axes[idx]
        if candidate in used:
            candidate = f"__ragged_axis_{idx}"
            while candidate in used:
                candidate = f"_{candidate}"
        used.add(candidate)
        logical_list.append(candidate)
    return tuple(logical_list)


def _collect_runtime_root_ragged_meta(
    mapspecs: Sequence[MapSpec],
    root_ragged_inputs: Mapping[str, RaggedArray],
    produced_names: AbstractSet[str],
    meta: dict[str, RaggedArrayMeta],
) -> None:
    for name, ra in root_ragged_inputs.items():
        if name in produced_names or name in meta:
            continue
        specs = [s for ms in mapspecs for s in ms.inputs if s.name == name]
        if not specs:
            meta[name] = RaggedArrayMeta(
                name=name,
                parent_axes=ra.parent_axes,
                ragged_axis=ra.ragged_axis,
                extra_external_axes=ra.extra_axes,
                internal_axes=(),
                logical_axes=ra.logical_axes,
            )
            continue
        ra_r_pos = ra.logical_axes.index(ra.ragged_axis)
        ra_parent_pos = tuple(ra.logical_axes.index(ax) for ax in ra.parent_axes)
        ra_extra_pos = tuple(ra.logical_axes.index(ax) for ax in ra.extra_axes)
        logical = _infer_runtime_root_logical_axes(name, ra, specs, ra_r_pos)
        meta[name] = RaggedArrayMeta(
            name=name,
            parent_axes=tuple(logical[p] for p in ra_parent_pos),
            ragged_axis=logical[ra_r_pos],
            extra_external_axes=tuple(logical[p] for p in ra_extra_pos),
            internal_axes=(),
            logical_axes=logical,
        )


def _logical_axes_for_spec(
    spec: ArraySpec,
    all_axes: dict[str, dict[int, str]],
) -> tuple[str, ...]:
    named = all_axes.get(spec.name, {})
    used = set(named.values())
    out: list[str] = []
    for pos in range(len(spec.axes)):
        if pos in named:
            out.append(named[pos])
        else:
            candidate = f"__unnamed_{pos}"
            while candidate in used:
                candidate = f"_{candidate}"
            used.add(candidate)
            out.append(candidate)
    return tuple(out)


def _downstream_axes_after_ragged(
    root_name: str,
    ragged_axis: str,
    mapspecs: Sequence[MapSpec],
) -> set[str]:
    reachable: set[str] = {root_name}
    axes_after: set[str] = set()
    changed = True
    while changed:
        changed = False
        for ms in mapspecs:
            if not ms.is_ragged_consumer or ms.ragged_axis != ragged_axis:
                continue
            if not any(s.has_ragged and s.name in reachable for s in ms.inputs):
                continue
            for o in ms.outputs:
                if o.has_ragged and o.ragged_axis == ragged_axis:
                    o_r_pos = o.indices.index(ragged_axis)
                    axes_after.update(o.indices[o_r_pos + 1 :])
                    if o.name not in reachable:
                        reachable.add(o.name)
                        changed = True
    return axes_after


def _collect_root_ragged_meta(
    mapspecs: Sequence[MapSpec],
    all_axes: dict[str, dict[int, str]],
    produced_names: AbstractSet[str],
    meta: dict[str, RaggedArrayMeta],
) -> set[str]:
    static_roots: set[str] = set()
    for ms in mapspecs:
        for spec in ms.inputs:
            if not spec.ragged_axes or spec.name in produced_names or spec.name in meta:
                continue
            r = spec.ragged_axis
            assert r is not None
            r_pos = _check_ragged_preceded_by_parent(spec, r)
            # Positions sliced with ':' before j* across any ragged consumer of this
            # root input are treated as leading extra/broadcast axes statically;
            # runtime validation enforces that actual parent axes are never sliced.
            sliced_before = {
                pos
                for ms2 in mapspecs
                for s2 in ms2.inputs
                if s2.name == spec.name and s2.has_ragged
                for pos in range(min(r_pos, len(s2.axes)))
                if s2.axes[pos] is None
            }
            logical = _logical_axes_for_spec(spec, all_axes)
            candidates = tuple(
                logical[pos]
                for pos in range(r_pos)
                if pos not in sliced_before and pos in all_axes.get(spec.name, {})
            )
            if not candidates:
                msg = f"Column slicing across ragged axis '{r}*' is not supported in `{spec}`."
                raise ValueError(msg)
            axes_after = _downstream_axes_after_ragged(spec.name, r, mapspecs)
            parent_axes = tuple(ax for ax in candidates if ax not in axes_after)
            if not parent_axes:
                msg = (
                    f"Parent axis(es) {candidates} cannot appear after ragged axis '{r}*'"
                    f" for root input `{spec}`."
                )
                raise ValueError(msg)
            extra_axes = tuple(ax for ax in logical if ax not in parent_axes and ax != r)
            meta[spec.name] = RaggedArrayMeta(
                name=spec.name,
                parent_axes=parent_axes,
                ragged_axis=r,
                extra_external_axes=extra_axes,
                internal_axes=(),
                logical_axes=logical,
            )
            static_roots.add(spec.name)
    return static_roots


def _connected_components(graph: Mapping[str, set[str]]) -> list[set[str]]:
    visited: set[str] = set()
    components: list[set[str]] = []
    for start in graph:
        if start in visited:
            continue
        comp: set[str] = set()
        stack = [start]
        while stack:
            node = stack.pop()
            if node not in visited:
                visited.add(node)
                comp.add(node)
                stack.extend(graph[node] - visited)
        components.append(comp)
    return components


def _narrow_component_static_roots(
    comp: set[str],
    ragged_axis: str,
    meta: dict[str, RaggedArrayMeta],
    static_roots: AbstractSet[str],
) -> None:
    comp_static = comp & static_roots
    if not comp_static:
        return
    members = [m for m in comp if m in meta]
    if len(members) <= 1 or any(meta[m].ragged_axis != ragged_axis for m in members):
        return
    first = meta[members[0]].parent_axes
    other_sets = [set(meta[m].parent_axes) for m in members[1:]]
    common = tuple(ax for ax in first if all(ax in s for s in other_sets))
    if not common:
        return
    common_set = set(common)
    if any(
        tuple(ax for ax in meta[m].parent_axes if ax in common_set) != common for m in members
    ) or any(m not in static_roots and meta[m].parent_axes != common for m in members):
        return
    for s in comp_static:
        m = meta[s]
        if m.parent_axes != common:
            meta[s] = RaggedArrayMeta(
                name=m.name,
                parent_axes=common,
                ragged_axis=m.ragged_axis,
                extra_external_axes=tuple(
                    ax for ax in m.logical_axes if ax not in common_set and ax != ragged_axis
                ),
                internal_axes=m.internal_axes,
                logical_axes=m.logical_axes,
            )


def _refine_static_root_parents(
    mapspecs: Sequence[MapSpec],
    meta: dict[str, RaggedArrayMeta],
    static_roots: AbstractSet[str],
) -> None:
    if not static_roots:
        return
    adj: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for ms in mapspecs:
        if not ms.is_ragged_consumer:
            continue
        r = ms.ragged_axis
        assert r is not None
        nodes = [s.name for s in (*ms.inputs, *ms.outputs) if s.has_ragged and s.ragged_axis == r]
        graph = adj[r]
        for node in nodes:
            graph[node].update(nodes)
    for r, graph in adj.items():
        for comp in _connected_components(graph):
            _narrow_component_static_roots(comp, r, meta, static_roots)


def _propagate_ragged_consumer_meta(
    mapspecs: Sequence[MapSpec],
    meta: dict[str, RaggedArrayMeta],
) -> None:
    changed = True
    while changed:
        changed = False
        for ms in mapspecs:
            if not ms.is_ragged_consumer:
                continue
            ragged_inputs = [s for s in ms.inputs if s.ragged_axes]
            if not all(s.name in meta for s in ragged_inputs):
                continue
            parent_axes = meta[ragged_inputs[0].name].parent_axes
            for s in ragged_inputs[1:]:
                if meta[s.name].parent_axes != parent_axes:
                    msg = (
                        f"Ragged inputs in `{ms}` have incompatible parent axes:"
                        f" {parent_axes} vs {meta[s.name].parent_axes}."
                    )
                    raise ValueError(msg)
            r = ms.ragged_axis
            assert r is not None
            for s in ragged_inputs:
                _check_no_column_slicing(s, meta[s.name])
            for o in ms.outputs:
                if o.name in meta:
                    continue
                _check_no_parent_after_ragged(o, parent_axes, r, ms)
                external_axes = tuple(ax for ax in o.indices if ax in ms.input_indices)
                internal_axes = tuple(ax for ax in o.indices if ax not in ms.input_indices)
                extra_external = tuple(
                    ax for ax in external_axes if ax not in parent_axes and ax != r
                )
                meta[o.name] = RaggedArrayMeta(
                    name=o.name,
                    parent_axes=parent_axes,
                    ragged_axis=r,
                    extra_external_axes=extra_external,
                    internal_axes=internal_axes,
                    logical_axes=o.indices,
                )
                changed = True


def _named_axes_by_position(mapspecs: Sequence[MapSpec]) -> dict[str, dict[int, str]]:
    axes: dict[str, dict[int, str]] = defaultdict(dict)
    for mapspec in mapspecs:
        for arrayspec in itertools.chain(mapspec.inputs, mapspec.outputs):
            for i, axis in enumerate(arrayspec.axes):
                if axis is not None:
                    axes[arrayspec.name][i] = axis
    return axes


def analyze_ragged_mapspecs(
    mapspecs: Sequence[MapSpec],
    internal_shapes: Mapping[str, Any] | None = None,
    *,
    produced_names: AbstractSet[str] | None = None,
    root_ragged_inputs: Mapping[str, RaggedArray] | None = None,
) -> dict[str, RaggedArrayMeta]:
    """Validate ragged MapSpecs across a pipeline and return static metadata per ragged array."""
    if not any(ms.has_ragged for ms in mapspecs) and not root_ragged_inputs:
        return {}

    all_axes = _named_axes_by_position(mapspecs)
    all_produced: set[str] = {o.name for ms in mapspecs for o in ms.outputs}
    if produced_names is not None:
        all_produced.update(produced_names)
    meta: dict[str, RaggedArrayMeta] = {}
    _collect_ragged_producer_meta(mapspecs, internal_shapes, meta)
    if root_ragged_inputs:
        _collect_runtime_root_ragged_meta(mapspecs, root_ragged_inputs, all_produced, meta)
    static_roots = _collect_root_ragged_meta(mapspecs, all_axes, all_produced, meta)
    _refine_static_root_parents(mapspecs, meta, static_roots)
    _propagate_ragged_consumer_meta(mapspecs, meta)
    _validate_ragged_usage_consistency(mapspecs, meta, all_produced)
    return meta


def _validate_ragged_usage_consistency(
    mapspecs: Sequence[MapSpec],
    meta: dict[str, RaggedArrayMeta],
    produced_names: AbstractSet[str],
) -> None:
    for ms in mapspecs:
        for spec in ms.inputs:
            if spec.has_ragged and spec.name in produced_names:
                assert spec.ragged_axis is not None
                if spec.name not in meta:
                    msg = (
                        f"Input `{spec}` in `{ms}` indexes axis '{spec.ragged_axis}*' as ragged,"
                        f" but '{spec.name}' is produced as a regular array."
                        " Ragged outputs require a producer MapSpec with at least one regular"
                        f" parent axis and '*' on the ragged output axis"
                        f" (e.g. `x[i] -> {spec.name}[i, {spec.ragged_axis}*]`)."
                    )
                    raise ValueError(msg)
                m = meta[spec.name]
                spec_r_pos = spec.axes.index(spec.ragged_axis)
                meta_r_pos = m.logical_axes.index(m.ragged_axis)
                if spec_r_pos != meta_r_pos:
                    msg = (
                        f"Input `{spec}` in `{ms}` marks axis '{spec.ragged_axis}*' at"
                        f" dimension {spec_r_pos}, but '{spec.name}' is ragged along"
                        f" '{m.ragged_axis}' at dimension {meta_r_pos}."
                    )
                    raise ValueError(msg)
        for spec in (*ms.inputs, *ms.outputs):
            if spec.name not in meta:
                continue
            m = meta[spec.name]
            r_pos = m.logical_axes.index(m.ragged_axis)
            r_ax = spec.axes[r_pos]
            if r_ax is not None:
                if r_ax not in spec.ragged_axes:
                    msg = (
                        f"Array '{spec.name}' is ragged along axis '{m.ragged_axis}';"
                        f" index it as '{m.ragged_axis}*' or slice it with ':' in `{ms}`."
                    )
                    raise ValueError(msg)
                _check_no_column_slicing(spec, m)
