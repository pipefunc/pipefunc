"""Ragged execution helpers: lazy input views, producer canonicalization, and guards."""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from pipefunc._utils import at_least_tuple

from ._ragged import _ERROR_TYPES, RaggedArray, RaggedLayout, as_row, validate_parent_dims
from ._shapes import external_shape_from_mask

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from pipefunc import PipeFunc

    from ._mapspec import MapSpec
    from ._result import StoreType
    from ._run_info import RunInfo
    from ._types import ShapeTuple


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
        last = self._last
        if last is None or last[0] != p:
            idx = tuple(int(i) for i in np.unravel_index(p, self.layout.parent_shape))
            row = self.source[idx]
            self._last = (p, row)
            return row
        return last[1]

    def __getitem__(self, key: Any) -> Any:
        key = key if isinstance(key, tuple) else (key,)
        layout = self.layout
        if self.flat:
            if not self.rows:
                return self.source[key if len(key) > 1 else key[0]]
            p, local = layout.locate(key[0])
            row = self._row(p)
            return row if isinstance(row, _ERROR_TYPES) else row[local]
        n = len(layout.parent_shape)
        parents, extra = key[:n], key[n + 1 :]
        p = int(np.ravel_multi_index(parents, layout.parent_shape))
        if self.rows:
            return self._row(p)
        sl = slice(int(layout.offsets[p]), int(layout.offsets[p + 1]))
        return self.source[(sl, *extra) if extra else sl]

    def materialize(self) -> RaggedArray:
        if self.rows:
            return RaggedArray.from_rows(self.source.to_array())
        values = (
            np.ma.getdata(self.source.to_array())
            if hasattr(self.source, "to_array")
            else self.source
        )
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
    """Wrap ragged and parent-joined inputs in lazy views (or materialize whole arrays)."""
    info = run_info.ragged
    spec = func.mapspec
    by_name = {x.name: x for x in spec.inputs} if spec is not None else {}
    group = spec.ragged_group if spec is not None else None
    consumer = group is not None and spec is not None and not spec.is_ragged_producer
    layout: RaggedLayout | None = None
    if consumer:
        assert spec is not None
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
            and p in by_name
            and group is not None
            and set(group[:-1]) & set(by_name[p].axes)
        ):
            assert layout is not None
            validate_parent_dims(
                by_name[p],
                run_info.resolved_shapes[p],
                group,
                layout.parent_shape,
            )
            positions = tuple(group.index(a) if a in group[:-1] else None for a in by_name[p].axes)
            kwargs[p] = ParentView(value, layout, positions)


def rows_postprocess(
    outputs: tuple[Any, ...],
    index: int,
    positions: tuple[int, ...],
    expected_lengths: npt.NDArray[np.int64] | None,
    source: str,
) -> tuple[Any, ...]:
    """Canonicalize producer rows and enforce equal / resumed per-parent lengths."""
    out = list(outputs)
    err = next((out[k] for k in positions if isinstance(out[k], _ERROR_TYPES)), None)
    if err is not None:
        for k in positions:
            if not isinstance(out[k], _ERROR_TYPES):
                out[k] = err
        length = 1
    else:
        for k in positions:
            out[k] = as_row(out[k])
        lengths = {len(out[k]) for k in positions}
        if len(lengths) > 1:
            msg = f"Ragged outputs sharing an axis returned different lengths: {sorted(lengths)}."
            raise ValueError(msg)
        length = next(iter(lengths))
    if expected_lengths is not None and length != int(expected_lengths[index]):
        msg = f"The ragged layout of `{source}` changed since the previous run; use `resume=False`."
        raise ValueError(msg)
    return tuple(out)


def prepare_producer(
    mapspec: MapSpec,
    shape: ShapeTuple,
    mask: tuple[bool, ...],
    run_info: RunInfo,
) -> tuple[functools.partial[tuple[Any, ...]], npt.NDArray[np.int64]]:
    """Create the row postprocessor and per-parent length buffer for a ragged producer."""
    positions = tuple(k for k, o in enumerate(mapspec.outputs) if o.ragged_axis is not None)
    source = mapspec.outputs[positions[0]].name
    ext_shape = tuple(int(d) for d in external_shape_from_mask(shape, mask))
    prev = run_info.ragged_layouts.get(source)
    if prev is not None and prev.parent_shape != ext_shape:
        msg = f"The ragged layout of `{source}` changed since the previous run; use `resume=False`."
        raise ValueError(msg)
    expected_lengths = None if prev is None else prev.lengths.ravel()
    post = functools.partial(
        rows_postprocess,
        positions=positions,
        expected_lengths=expected_lengths,
        source=source,
    )
    return post, np.zeros(math.prod(ext_shape), dtype=np.int64)


def row_length(mapspec: MapSpec, outputs: Sequence[Any]) -> int:
    """Return the row length of the first ragged output (1 for error sentinels)."""
    pos = next(k for k, o in enumerate(mapspec.outputs) if o.ragged_axis is not None)
    o = outputs[pos]
    return int(o.shape[0]) if hasattr(o, "shape") and o.shape else 1


def finish_ragged(
    func: PipeFunc,
    run_info: RunInfo,
    store: dict[str, StoreType],
    lengths: npt.NDArray[np.int64] | None,
    mask: tuple[bool, ...],
    shape: ShapeTuple,
    result: tuple[Any, ...] | None,
) -> tuple[Any, ...] | None:
    """Register producer layout and wrap ragged results in ``RaggedArray``."""
    names = at_least_tuple(func.output_name)
    ragged = {k for k, name in enumerate(names) if name in run_info.ragged}
    source = run_info.ragged[names[min(ragged)]].source
    if lengths is not None:
        layout = RaggedLayout.from_lengths(external_shape_from_mask(shape, mask), lengths)  # type: ignore[arg-type]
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


def reject_ragged(mapspecs: Sequence[MapSpec], feature: str) -> None:
    """Raise ``NotImplementedError`` if any mapspec contains a ragged axis."""
    if any(spec.ragged_group is not None for spec in mapspecs):
        msg = f"{feature} is not supported for pipelines with ragged arrays."
        raise NotImplementedError(msg)
