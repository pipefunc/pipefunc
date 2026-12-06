"""Runner helpers for ragged arrays (views, producer row postprocessing, layout registration)."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import numpy as np

from pipefunc._utils import at_least_tuple, prod
from pipefunc.exceptions import ErrorSnapshot, PropagatedErrorSnapshot

from ._ragged import RaggedArray, RaggedLayout, as_row
from ._shapes import external_shape_from_mask, shape_is_resolved

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pipefunc import PipeFunc

    from ._mapspec import MapSpec
    from ._result import StoreType
    from ._run_info import RunInfo
    from ._types import ShapeTuple

_ERR = (ErrorSnapshot, PropagatedErrorSnapshot)


class RaggedView:
    """Lazy view of a ragged array, indexable by ``_select_kwargs``."""

    def __init__(self, source: Any, layout: RaggedLayout, *, rows: bool, flat: bool) -> None:
        self.source = source
        self.layout = layout
        self.rows = rows
        self.flat = flat
        self._last: tuple[int, Any] | None = None

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_last": None}

    def _row(self, p: int) -> Any:
        if self._last is None or self._last[0] != p:
            self._last = (p, self.source[np.unravel_index(p, self.layout.parent_shape)])
        return self._last[1]

    def __getitem__(self, key: Any) -> Any:
        key = key if isinstance(key, tuple) else (key,)
        lay = self.layout
        if self.flat:
            if not self.rows:
                return self.source[key if len(key) > 1 else key[0]]
            p, local = lay.locate(key[0])
            row = self._row(p)
            return row if isinstance(row, _ERR) else row[local]
        n = len(lay.parent_shape)
        parents, extra = key[:n], key[n + 1 :]
        if not all(isinstance(k, (int, np.integer)) for k in parents):
            msg = "Partial reductions over parent axes of a ragged array are not supported."
            raise NotImplementedError(msg)
        p = int(np.ravel_multi_index(parents, lay.parent_shape))
        if self.rows:
            return self._row(p)
        sl = slice(int(lay.offsets[p]), int(lay.offsets[p + 1]))
        return self.source[(sl, *extra)]

    def materialize(self) -> RaggedArray:
        """Materialize this view into an in-memory ``RaggedArray``."""
        values = self.source.to_array() if hasattr(self.source, "to_array") else self.source
        if self.rows:
            return RaggedArray.from_rows(values)
        return RaggedArray._from_layout(values, self.layout)


class ParentView:
    """Index an array defined on parent axes by the flat ragged index."""

    def __init__(
        self,
        source: Any,
        layout: RaggedLayout,
        positions: tuple[int | None, ...],
    ) -> None:
        self.source = source
        self.layout = layout
        self.positions = positions

    def __getitem__(self, key: Any) -> Any:
        key = key if isinstance(key, tuple) else (key,)
        parent = np.unravel_index(self.layout.locate(key[0])[0], self.layout.parent_shape)
        rest = iter(key[1:])
        src = tuple(int(parent[p]) if p is not None else next(rest) for p in self.positions)
        return self.source[src[0] if len(src) == 1 else src]


def wrap_inputs(func: PipeFunc, kwargs: dict[str, Any], run_info: RunInfo) -> None:
    """Wrap ragged and parent-joined inputs in views or materialized ``RaggedArray``s."""
    info = run_info.ragged
    spec = func.mapspec
    by_name = {x.name: x for x in spec.inputs} if spec is not None else {}
    group = spec.ragged_group if spec is not None else None
    consumer = group is not None and spec is not None and not spec.is_ragged_producer
    layout: RaggedLayout | None = None
    if consumer and spec is not None:
        sources = {info[x.name].source for x in spec.inputs if x.ragged_axis is not None}
        layouts = [run_info.ragged_layouts[s] for s in sources]
        layout = layouts[0]
        if any(lay != layout for lay in layouts[1:]):
            msg = f"Ragged inputs of `{func.output_name}` do not share the same layout."
            raise ValueError(msg)
    for p, value in list(kwargs.items()):
        if p in info:
            lay = run_info.ragged_layouts[info[p].source]
            source = value.values if isinstance(value, RaggedArray) else value
            flat = consumer and p in by_name and by_name[p].ragged_axis is not None
            view = RaggedView(source, lay, rows=info[p].rows, flat=flat)
            kwargs[p] = view if p in by_name else view.materialize()
        elif (
            consumer
            and group is not None
            and layout is not None
            and p in by_name
            and set(group[:-1]) & set(by_name[p].axes)
        ):
            positions = tuple(
                group.index(a) if a is not None and a in group[:-1] else None
                for a in by_name[p].axes
            )
            kwargs[p] = ParentView(value, layout, positions)


def rows_postprocess(
    outputs: tuple[Any, ...],
    positions: tuple[int, ...],
) -> tuple[Any, ...]:
    """Canonicalize ragged producer rows and verify equal lengths across shared outputs."""
    out = list(outputs)
    for k in positions:
        out[k] = as_row(out[k])
    lens = {1 if isinstance(out[k], _ERR) else len(out[k]) for k in positions}
    if len(lens) > 1:
        msg = f"Ragged outputs sharing an axis returned different lengths: {sorted(lens)}."
        raise ValueError(msg)
    return tuple(out)


def prepare_producer(
    mapspec: MapSpec,
    shape: ShapeTuple,
    mask: tuple[bool, ...],
) -> tuple[functools.partial[tuple[Any, ...]], np.ndarray]:
    """Create the row postprocessor and per-parent length array for a ragged producer."""
    positions = tuple(k for k, o in enumerate(mapspec.outputs) if o.ragged_axis is not None)
    post = functools.partial(rows_postprocess, positions=positions)
    parent_shape = external_shape_from_mask(shape, mask)
    assert shape_is_resolved(parent_shape)
    return post, np.zeros(prod(parent_shape), dtype=np.int64)


def row_length(outputs: Sequence[Any], position: int) -> int:
    """Return the row length of the ragged producer output at ``position``."""
    o = outputs[position]
    shape = getattr(o, "shape", ())
    return int(shape[0]) if shape else 1


def finish_ragged(
    func: PipeFunc,
    run_info: RunInfo,
    store: dict[str, StoreType],
    mask: tuple[bool, ...],
    lengths: np.ndarray | None,
    shape: tuple[int, ...],
    result: tuple[np.ndarray, ...] | None,
) -> tuple[Any, ...] | None:
    """Register producer layout and wrap ragged results into ``RaggedArray``s."""
    names = at_least_tuple(func.output_name)
    ragged = {k for k, name in enumerate(names) if name in run_info.ragged}
    source = run_info.ragged[names[min(ragged)]].source
    if lengths is not None:
        parent_shape = external_shape_from_mask(shape, mask)
        assert shape_is_resolved(parent_shape)
        layout = RaggedLayout.from_lengths(parent_shape, lengths)
        run_info.register_ragged_layout(source, layout, store)
        if result is None:
            return None
        return tuple(RaggedArray.from_rows(r) if k in ragged else r for k, r in enumerate(result))
    if result is None:
        return None
    layout = run_info.ragged_layouts[source]
    return tuple(
        RaggedArray._from_layout(r, layout) if k in ragged else r for k, r in enumerate(result)
    )
