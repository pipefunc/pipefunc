from __future__ import annotations

import functools
import json
import shutil
import tempfile
import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import cloudpickle
import numpy as np

from pipefunc._utils import at_least_tuple, dump, equal_dicts, first, load
from pipefunc._version import __version__
from pipefunc.helpers import FileArray, FileValue

from ._adaptive_scheduler_slurm_executor import is_slurm_executor
from ._mapspec import MapSpec, RaggedArrayMeta, analyze_ragged_mapspecs, mapspec_axes
from ._ragged import RaggedLayout, load_ragged_offsets, save_ragged_offsets
from ._result import DirectValue
from ._shapes import (
    _coerce_root_ragged_input,
    external_shape_from_mask,
    internal_shape_from_mask,
    map_shapes,
    normalize_ragged_inputs,
    shape_and_mask_from_mapspec,
    shape_is_resolved,
)
from ._storage_array._base import StorageBase, get_storage_class

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from concurrent.futures import Executor

    from pipefunc import Pipeline
    from pipefunc._pipeline._types import OUTPUT_TYPE

    from ._result import StoreType
    from ._types import ShapeDict, ShapeTuple, UserShapeDict


@dataclass(frozen=True, eq=True)
class RunInfo:
    """Information about a ``pipeline.map()`` run.

    The data in this class is immutable, except for ``resolved_shapes`` and
    ``ragged_layouts`` which are updated as new shapes/layouts are resolved.
    """

    inputs: dict[str, Any]
    defaults: dict[str, Any]
    all_output_names: set[str]
    shapes: dict[OUTPUT_TYPE, ShapeTuple]
    resolved_shapes: dict[OUTPUT_TYPE, ShapeTuple]
    internal_shapes: UserShapeDict | None
    shape_masks: dict[OUTPUT_TYPE, tuple[bool, ...]]
    run_folder: Path | None
    mapspecs_as_strings: list[str]
    storage: str | dict[OUTPUT_TYPE, str]
    error_handling: Literal["raise", "continue"] = "raise"
    pipefunc_version: str = __version__
    ragged_layouts: dict[str, RaggedLayout] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.run_folder is None:
            return
        self.dump()
        for input_name, value in self.inputs.items():
            input_path = _input_path(input_name, self.run_folder)
            dump(value, input_path)
        defaults_path = _defaults_path(self.run_folder)
        dump(self.defaults, defaults_path)

    @classmethod
    def create(
        cls: type[RunInfo],
        run_folder: str | Path | None,
        pipeline: Pipeline,
        inputs: dict[str, Any],
        internal_shapes: UserShapeDict | None = None,
        *,
        executor: dict[OUTPUT_TYPE, Executor] | None = None,
        storage: str | dict[OUTPUT_TYPE, str] | None,
        error_handling: Literal["raise", "continue"] = "raise",
        cleanup: bool | None = None,
        resume: bool = False,
        resume_validation: Literal["auto", "strict", "skip"] = "auto",
    ) -> RunInfo:
        resume = _handle_cleanup_deprecation(cleanup, resume, warning=True)
        storage, run_folder = _resolve_storage_and_run_folder(run_folder, storage)
        internal_shapes = _construct_internal_shapes(internal_shapes, pipeline)
        inputs, root_layouts = normalize_ragged_inputs(pipeline, inputs)
        ragged_meta = analyze_ragged_mapspecs(pipeline.mapspecs(ordered=False), internal_shapes)
        defaults = _normalize_ragged_defaults(pipeline, inputs, ragged_meta)
        old_run_info: RunInfo | None = None
        if run_folder is not None:
            if not resume:
                _cleanup_run_folder(run_folder)
            else:
                old_run_info = _compare_to_previous_run_info(
                    pipeline,
                    run_folder,
                    inputs,
                    defaults,
                    internal_shapes,
                    root_layouts,
                    ragged_meta,
                    resume_validation,
                    error_handling,
                )
        _check_inputs(pipeline, inputs)
        _maybe_inputs_to_disk_for_slurm(pipeline, inputs, run_folder, executor)
        shapes, masks = map_shapes(pipeline, inputs, internal_shapes)
        resolved_shapes = shapes.copy()
        ragged_layouts = dict(root_layouts)
        if old_run_info is not None:
            for name, layout in old_run_info.ragged_layouts.items():
                ragged_layouts.setdefault(name, layout)
            for shape_key, old_shape in old_run_info.resolved_shapes.items():
                if shape_key in resolved_shapes and not shape_is_resolved(
                    resolved_shapes[shape_key],
                ):
                    resolved_shapes[shape_key] = old_shape
        return cls(
            inputs=inputs,
            defaults=defaults,
            all_output_names=pipeline.all_output_names,
            shapes=shapes,
            resolved_shapes=resolved_shapes,
            internal_shapes=internal_shapes,
            shape_masks=masks,
            mapspecs_as_strings=pipeline.mapspecs_as_strings,
            run_folder=run_folder,
            storage=storage,
            error_handling=error_handling,
            ragged_layouts=ragged_layouts,
        )

    def storage_class(self, output_name: OUTPUT_TYPE) -> type[StorageBase]:
        if isinstance(self.storage, str):
            return get_storage_class(self.storage)
        default: str | None = self.storage.get("")
        storage: str | None = self.storage.get(output_name, default)
        if storage is None:
            msg = (
                f"Cannot find storage class for `{output_name}`."
                f" Either add `storage[{output_name}] = ...` or"
                ' use a default by setting `storage[""] = ...`.'
            )
            raise ValueError(msg)
        return get_storage_class(storage)

    def init_store(self) -> dict[str, StoreType]:
        store: dict[str, StoreType] = {}
        name_mapping = {at_least_tuple(name): name for name in self.shapes}
        # Initialize StorageBase instances for each map spec output
        for mapspec in self.mapspecs:
            # `mapspec.output_names` is always tuple, even for single output
            output_name: OUTPUT_TYPE = name_mapping[mapspec.output_names]
            if mapspec.inputs:
                storage_class = self.storage_class(output_name)
                if mapspec.has_ragged and len(mapspec.output_names) > 1:
                    for name in mapspec.output_names:
                        shape = self.resolved_shapes.get(name, self.resolved_shapes[output_name])
                        mask = self.shape_masks.get(name, self.shape_masks[output_name])
                        store[name] = _init_array(name, shape, mask, storage_class, self.run_folder)
                else:
                    shape = self.resolved_shapes[output_name]
                    mask = self.shape_masks[output_name]
                    arrays = _init_arrays(output_name, shape, mask, storage_class, self.run_folder)
                    store.update(zip(mapspec.output_names, arrays))

        # Set up paths or DirectValue for outputs not initialized as StorageBase
        for output_name in self.all_output_names:
            if output_name not in store:
                store[output_name] = (
                    _output_path(output_name, self.run_folder)
                    if isinstance(self.run_folder, Path)
                    else DirectValue()
                )
        return store

    @property
    def input_paths(self) -> dict[str, Path]:
        if self.run_folder is None:  # pragma: no cover
            msg = "Cannot get `input_paths` without `run_folder`."
            raise ValueError(msg)
        return {k: _input_path(k, self.run_folder) for k in self.inputs}

    @property
    def defaults_path(self) -> Path:
        if self.run_folder is None:  # pragma: no cover
            msg = "Cannot get `defaults_path` without `run_folder`."
            raise ValueError(msg)
        return _defaults_path(self.run_folder)

    @functools.cached_property
    def mapspecs(self) -> list[MapSpec]:
        return [MapSpec.from_string(ms) for ms in self.mapspecs_as_strings]

    @functools.cached_property
    def ragged_meta(self) -> dict[str, RaggedArrayMeta]:
        return analyze_ragged_mapspecs(self.mapspecs, self.internal_shapes)

    def dump(self) -> None:
        """Dump the RunInfo to a file."""
        if self.run_folder is None:
            return
        path = self.path(self.run_folder)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.ragged_layouts:
            save_ragged_offsets(self.ragged_layouts, _ragged_offsets_path(self.run_folder))
        data: dict[str, Any] = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in {"inputs", "defaults", "ragged_layouts"}
        }
        # Here .relative_to to lstrip(run_folder) prefix for both input_paths and defaults_path
        # We used to *not* do this in versions <=0.86.0, see _legacy_fix
        data["input_paths"] = {
            k: str(v.relative_to(self.run_folder)) for k, v in self.input_paths.items()
        }
        data["all_output_names"] = sorted(data["all_output_names"])
        dicts_with_tuples = ["shapes", "shape_masks", "resolved_shapes"]
        if isinstance(self.storage, dict):
            dicts_with_tuples.append("storage")
        for key in dicts_with_tuples:
            data[key] = {_maybe_tuple_to_str(k): v for k, v in data[key].items()}
        data["run_folder"] = str(data["run_folder"].absolute())
        data["defaults_path"] = str(self.defaults_path.relative_to(self.run_folder))
        data["ragged_layouts"] = {
            name: layout.to_metadata() for name, layout in self.ragged_layouts.items()
        }
        with path.open("w") as f:
            json.dump(data, f, indent=4)

    @classmethod
    def load(cls: type[RunInfo], run_folder: str | Path) -> RunInfo:
        path = cls.path(run_folder)  # run_info.json
        run_folder_abs = path.absolute().parent
        with path.open() as f:
            data = json.load(f)
        _legacy_fix(data, run_folder_abs)
        data["input_paths"] = {k: run_folder_abs / v for k, v in data["input_paths"].items()}
        data["all_output_names"] = set(data["all_output_names"])
        if isinstance(data["storage"], dict):
            data["storage"] = {_maybe_str_to_tuple(k): v for k, v in data["storage"].items()}
        for key in ["shapes", "shape_masks", "resolved_shapes"]:
            data[key] = {_maybe_str_to_tuple(k): tuple(v) for k, v in data[key].items()}
        if data["internal_shapes"] is not None:
            data["internal_shapes"] = {
                k: tuple(v) if isinstance(v, list) else v
                for k, v in data["internal_shapes"].items()
            }
        raw_layouts = data.pop("ragged_layouts", {})
        if raw_layouts:
            offsets_map = load_ragged_offsets(_ragged_offsets_path(run_folder_abs))
            data["ragged_layouts"] = {
                name: RaggedLayout.from_metadata(meta, offsets_map[name])
                for name, meta in raw_layouts.items()
            }
        else:
            data["ragged_layouts"] = {}
        data["run_folder"] = run_folder_abs
        data["inputs"] = {k: load(v) for k, v in data.pop("input_paths").items()}
        data["defaults"] = load(run_folder_abs / data.pop("defaults_path"))
        return cls(**data)

    @staticmethod
    def path(run_folder: str | Path) -> Path:
        return Path(run_folder) / "run_info.json"

    def register_ragged_layout(
        self,
        names: Sequence[str],
        layout: RaggedLayout,
        store: dict[str, StoreType],
        *,
        full_shapes: Mapping[str, ShapeTuple] | None = None,
        dump: bool = True,
    ) -> None:
        """Record a resolved ``RaggedLayout`` and propagate downstream ragged/regular shapes."""
        has_updated = False
        for name in names:
            if self.ragged_layouts.get(name) != layout:
                self.ragged_layouts[name] = layout
                has_updated = True
            if full_shapes is not None and name in full_shapes:
                new_shape = full_shapes[name]
                if self.resolved_shapes.get(name) != new_shape:
                    self.resolved_shapes[name] = new_shape
                    _update_shape_in_store(new_shape, self.shape_masks[name], store, name)
                    has_updated = True
        if self._propagate_ragged_shapes(store):
            has_updated = True
        if has_updated and dump:
            self.dump()

    def resolve_downstream_shapes(
        self,
        output_name: str,
        store: dict[str, StoreType],
        output: Any | None = None,
        shape: tuple[int, ...] | None = None,
    ) -> None:
        if output_name not in self.resolved_shapes:
            return
        if self.ragged_meta:
            self._resolve_downstream_shapes_ragged(output_name, store, output=output, shape=shape)
            return
        if shape_is_resolved(self.resolved_shapes[output_name]):
            return
        # After a new shape is known, update downstream shapes
        internal: ShapeDict = {
            name: internal_shape_from_mask(shape, self.shape_masks[name])
            for name, shape in self.resolved_shapes.items()
            if not isinstance(name, tuple)
        }
        if output is not None:
            assert shape is None
            shape = np.shape(output)
        assert shape is not None
        internal[output_name] = internal_shape_from_mask(shape, self.shape_masks[output_name])
        # RunInfo.mapspecs is topologically ordered
        mapspecs = {name: mapspec for mapspec in self.mapspecs for name in mapspec.output_names}
        has_updated = False
        for name, _shape in self.resolved_shapes.items():
            if not shape_is_resolved(_shape):
                mapspec = mapspecs[first(name)]
                new_shape, mask = shape_and_mask_from_mapspec(
                    mapspec,
                    self.resolved_shapes,
                    internal,
                )
                assert mask == self.shape_masks[name]
                self.resolved_shapes[name] = new_shape
                if shape_is_resolved(new_shape):
                    has_updated = True
                if not isinstance(name, tuple):
                    _update_shape_in_store(new_shape, mask, store, name)
                    internal[name] = internal_shape_from_mask(new_shape, self.shape_masks[name])
        if has_updated:
            self.dump()

    def _resolve_downstream_shapes_ragged(
        self,
        output_name: str,
        store: dict[str, StoreType],
        *,
        output: Any | None = None,
        shape: tuple[int, ...] | None = None,
    ) -> None:
        if output is not None:
            assert shape is None
            shape = np.shape(output)
        has_updated = False
        if shape is not None and self.resolved_shapes[output_name] != shape:
            mask = self.shape_masks[output_name]
            if len(shape) == len(mask):
                self.resolved_shapes[output_name] = shape
                _update_shape_in_store(shape, mask, store, output_name)
                has_updated = True
            else:
                # Output may have extra trailing dimensions beyond internal_shape
                new_int = internal_shape_from_mask(shape, mask)
                old_ext = external_shape_from_mask(self.resolved_shapes[output_name], mask)
                rebuilt = _reconstruct_shape(mask, old_ext, new_int)
                if self.resolved_shapes[output_name] != rebuilt:
                    self.resolved_shapes[output_name] = rebuilt
                    _update_shape_in_store(rebuilt, mask, store, output_name)
                    has_updated = True
        if self._propagate_ragged_shapes(store):
            has_updated = True
        if has_updated:
            self.dump()

    def _collect_known_axis_sizes(self) -> tuple[dict[str, int], dict[str, int]]:
        all_axes = mapspec_axes(self.mapspecs)
        axis_sizes: dict[str, int] = {}
        ragged_totals: dict[str, int] = {}

        for name, layout in self.ragged_layouts.items():
            ragged_totals[name] = layout.total
            axis_sizes.update(zip(layout.parent_axes, layout.parent_shape))

        for shape_key, sh in self.resolved_shapes.items():
            if isinstance(shape_key, tuple):
                continue
            if shape_key in self.ragged_meta:
                m = self.ragged_meta[shape_key]
                if sh and isinstance(sh[0], int):
                    ragged_totals.setdefault(shape_key, sh[0])
                axis_sizes.update(
                    (ax, size) for ax, size in zip(m.extra_axes, sh[1:]) if isinstance(size, int)
                )
            elif shape_key in all_axes:
                axis_sizes.update(
                    (ax, size) for ax, size in zip(all_axes[shape_key], sh) if isinstance(size, int)
                )
        return axis_sizes, ragged_totals

    def _apply_propagated_shape(
        self,
        output_name: str,
        new_shape: ShapeTuple,
        store: dict[str, StoreType],
    ) -> bool:
        if new_shape == self.resolved_shapes[output_name]:
            return False
        self.resolved_shapes[output_name] = new_shape
        _update_shape_in_store(new_shape, self.shape_masks[output_name], store, output_name)
        return True

    def _sync_primary_output_shape(self, output_key: OUTPUT_TYPE, primary: str) -> bool:
        if self.resolved_shapes[output_key] == self.resolved_shapes[primary]:
            return False
        self.resolved_shapes[output_key] = self.resolved_shapes[primary]
        return True

    def _propagate_ragged_producer_shapes(
        self,
        ms: MapSpec,
        output_key: OUTPUT_TYPE,
        *,
        axis_sizes: dict[str, int],
        ragged_totals: dict[str, int],
        store: dict[str, StoreType],
    ) -> bool:
        has_updated = False
        for o in ms.outputs:
            if o.has_ragged:
                t_dim: int | Literal["?"] = _lookup_dim(ragged_totals, o.name)
                new_shape: ShapeTuple = (t_dim,)
            else:
                new_shape = tuple(_lookup_dim(axis_sizes, ax) for ax in o.indices)
            has_updated |= self._apply_propagated_shape(o.name, new_shape, store)
        return has_updated | self._sync_primary_output_shape(output_key, ms._primary_output.name)

    def _propagate_ragged_consumer_shapes(
        self,
        ms: MapSpec,
        output_key: OUTPUT_TYPE,
        *,
        axis_sizes: dict[str, int],
        ragged_totals: dict[str, int],
        store: dict[str, StoreType],
    ) -> bool:
        has_updated = False
        ragged_ins = [s.name for s in ms.inputs if s.has_ragged]
        in_total = next((ragged_totals[n] for n in ragged_ins if n in ragged_totals), None)
        for o in ms.outputs:
            m = self.ragged_meta[o.name]
            old_sh = self.resolved_shapes[o.name]
            old_int = internal_shape_from_mask(old_sh, self.shape_masks[o.name])
            fallback: int | Literal["?"] = in_total if in_total is not None else "?"
            t_dim: int | Literal["?"] = ragged_totals.get(o.name, fallback)
            ext_dims: tuple[int | Literal["?"], ...] = tuple(
                _lookup_dim(axis_sizes, ax) for ax in m.extra_external_axes
            )
            int_dims: tuple[int | Literal["?"], ...] = tuple(
                old_d if isinstance(old_d, int) else _lookup_dim(axis_sizes, ax)
                for ax, old_d in zip(m.internal_axes, old_int)
            )
            axis_sizes.update(
                (ax, d) for ax, d in zip(m.internal_axes, int_dims) if isinstance(d, int)
            )
            if isinstance(t_dim, int):
                ragged_totals[o.name] = t_dim
            new_shape: ShapeTuple = (t_dim, *ext_dims, *int_dims)
            has_updated |= self._apply_propagated_shape(o.name, new_shape, store)
        return has_updated | self._sync_primary_output_shape(output_key, ms.outputs[0].name)

    def _propagate_regular_step_shapes(
        self,
        ms: MapSpec,
        output_key: OUTPUT_TYPE,
        *,
        axis_sizes: dict[str, int],
        store: dict[str, StoreType],
    ) -> bool:
        has_updated = False
        for o in ms.outputs:
            old_sh = self.resolved_shapes[o.name]
            old_mask = self.shape_masks[o.name]
            old_int = internal_shape_from_mask(old_sh, old_mask)
            int_idx = 0
            shape_list: list[int | Literal["?"]] = []
            for ax, is_ext in zip(o.indices, old_mask):
                if is_ext:
                    shape_list.append(_lookup_dim(axis_sizes, ax))
                else:
                    old_d = old_int[int_idx]
                    d: int | Literal["?"] = (
                        old_d if isinstance(old_d, int) else _lookup_dim(axis_sizes, ax)
                    )
                    if isinstance(d, int):
                        axis_sizes[ax] = d
                    shape_list.append(d)
                    int_idx += 1
            has_updated |= self._apply_propagated_shape(o.name, tuple(shape_list), store)
        return has_updated | self._sync_primary_output_shape(output_key, ms.outputs[0].name)

    def _propagate_ragged_shapes(self, store: dict[str, StoreType]) -> bool:
        axis_sizes, ragged_totals = self._collect_known_axis_sizes()
        name_mapping = {at_least_tuple(k): k for k in self.shapes}
        has_updated = False
        for ms in self.mapspecs:
            output_key = name_mapping[ms.output_names]
            if ms.is_ragged_producer:
                has_updated |= self._propagate_ragged_producer_shapes(
                    ms,
                    output_key,
                    axis_sizes=axis_sizes,
                    ragged_totals=ragged_totals,
                    store=store,
                )
            elif ms.is_ragged_consumer:
                has_updated |= self._propagate_ragged_consumer_shapes(
                    ms,
                    output_key,
                    axis_sizes=axis_sizes,
                    ragged_totals=ragged_totals,
                    store=store,
                )
            else:
                has_updated |= self._propagate_regular_step_shapes(
                    ms,
                    output_key,
                    axis_sizes=axis_sizes,
                    store=store,
                )
        return has_updated


def _lookup_dim(sizes: dict[str, int], key: str) -> int | Literal["?"]:
    return sizes.get(key, "?")


def _reconstruct_shape(
    mask: tuple[bool, ...],
    external: ShapeTuple,
    internal: ShapeTuple,
) -> ShapeTuple:
    ext_idx = 0
    int_idx = 0
    out: list[int | Literal["?"]] = []
    for m in mask:
        if m:
            out.append(external[ext_idx])
            ext_idx += 1
        else:
            out.append(internal[int_idx])
            int_idx += 1
    return tuple(out)


def _normalize_ragged_defaults(
    pipeline: Pipeline,
    inputs: dict[str, Any],
    ragged_meta: dict[str, RaggedArrayMeta],
) -> dict[str, Any]:
    if not ragged_meta:
        return pipeline.defaults
    defaults = dict(pipeline.defaults)
    for p in pipeline.topological_generations.root_args:
        if p in ragged_meta and p not in inputs and p in defaults:
            defaults[p] = _coerce_root_ragged_input(defaults[p], ragged_meta[p])
    return defaults


def _handle_cleanup_deprecation(
    cleanup: bool | None,
    resume: bool,
    stacklevel: int = 2,
    *,
    warning: bool = True,
) -> bool:
    """Handle deprecation of `cleanup` parameter."""
    if cleanup is not None:
        if warning:
            warnings.warn(
                "The 'cleanup' parameter is deprecated and will be removed in a future version. "
                "Use 'resume' instead: cleanup=False is equivalent to resume=True, "
                "cleanup=True is equivalent to resume=False",
                DeprecationWarning,
                stacklevel=stacklevel,
            )
        resume = not cleanup  # cleanup has priority over resume
    return resume


def _legacy_fix(data: dict, run_folder: Path) -> None:
    """Fix legacy format where paths included run_folder prefix.

    Paths (#898)
    ------------
    Legacy format (<=v0.86.0):
    - run_folder: "foo/my_run_folder"
    - input_paths: {"x": "foo/my_run_folder/inputs/x.cloudpickle"}
    - defaults_path: "foo/my_run_folder/defaults/defaults.cloudpickle"

    New format (>v0.86.0):
    - run_folder: /absolute/path/to/foo/my_run_folder
    - input_paths: {"x": "inputs/x.cloudpickle"}
    - defaults_path: "defaults/defaults.cloudpickle"

    Error handling (#854)
    ---------------------
    The ``error_handling`` field was introduced in v0.89.0. Older
    ``run_info.json`` files omit it, so we inject the default value to keep
    ``RunInfo.load`` backward compatible.

    Ragged layouts
    --------------
    Older ``run_info.json`` files omit ``ragged_layouts``, so we inject ``{}``.

    Parameters
    ----------
    data
        RunInfo data dict (modified in place).
    run_folder
        Original run_folder path detected at load time.

    """
    stored_run_folder = data["run_folder"]

    # ``error_handling`` was introduced in v0.89.0; older run_info.json files lack it
    # which would otherwise cause RunInfo(**data) to raise.
    data.setdefault("error_handling", "raise")
    data.setdefault("ragged_layouts", {})

    # Detect legacy: check if paths start with stored run_folder
    legacy_path = data["defaults_path"].startswith(stored_run_folder)

    if not legacy_path:
        return

    # Fix paths: strip the stored run_folder prefix
    stored_prefix = Path(stored_run_folder)

    data["run_folder"] = str(run_folder.resolve())
    data["defaults_path"] = str(Path(data["defaults_path"]).relative_to(stored_prefix))
    data["input_paths"] = {
        k: str(Path(v).relative_to(stored_prefix)) for k, v in data["input_paths"].items()
    }


# Max size for inputs in bytes (100 kB)
_MAX_SIZE_BYTES_INPUT = 100 * 1024


def _maybe_inputs_to_disk_for_slurm(
    pipeline: Pipeline,
    inputs: dict[str, Any],
    run_folder: Path | None,
    executor: dict[OUTPUT_TYPE, Executor] | None,
) -> None:
    """If `run_folder` is set, dump inputs to disk if large serialization required.

    Only relevant if the input is used in a SlurmExecutor.

    This automatically applies the fix described in
    https://github.com/pipefunc/pipefunc/blob/fbab121d/docs/source/concepts/slurm.md?plain=1#L263-L366
    """
    if run_folder is None:
        return
    for input_name, value in inputs.items():
        if not _input_used_in_slurm_executor(pipeline, input_name, executor):
            continue
        dumped = cloudpickle.dumps(value)
        if len(dumped) < _MAX_SIZE_BYTES_INPUT:
            continue
        warnings.warn(
            f"Input `{input_name}` is too large ({len(dumped) / 1024} kB), "
            "dumping to disk instead of serializing.",
            stacklevel=2,
        )
        input_path = _input_path(input_name, run_folder)
        path = input_path.with_suffix("")
        new_value: FileArray | FileValue
        if input_name in pipeline.mapspec_names:
            new_value = FileArray.from_data(value, path)
        else:
            new_value = FileValue.from_data(value, path)
        inputs[input_name] = new_value


def _update_shape_in_store(
    shape: ShapeTuple,
    mask: tuple[bool, ...],
    store: dict[str, StoreType],
    name: str,
) -> None:
    storage = store.get(name)
    if isinstance(storage, StorageBase):
        external_shape = external_shape_from_mask(shape, mask)
        internal_shape = internal_shape_from_mask(shape, mask)
        assert len(storage.shape) == len(external_shape)
        storage.shape = external_shape
        if len(storage.internal_shape) == len(internal_shape):
            storage.internal_shape = internal_shape
        storage._is_resolved = False
        for attr in ("resolved_shape", "resolved_internal_shape", "full_shape", "strides"):
            storage.__dict__.pop(attr, None)
        if storage.full_shape_is_resolved() and hasattr(storage, "_ensure_initialized"):
            storage._ensure_initialized()


def _requires_serialization(storage: str | dict[OUTPUT_TYPE, str]) -> bool:
    if isinstance(storage, str):
        return get_storage_class(storage).requires_serialization
    return any(get_storage_class(s).requires_serialization for s in storage.values())


def _resolve_storage_and_run_folder(
    run_folder: str | Path | None,
    storage: str | dict[OUTPUT_TYPE, str] | None,
) -> tuple[str | dict[OUTPUT_TYPE, str], Path | None]:
    if run_folder is not None:
        return storage or "file_array", Path(run_folder)

    if storage is None:
        return "dict", None

    if _requires_serialization(storage):
        temp_folder = Path(tempfile.mkdtemp())
        msg = f"{storage} storage requires a `run_folder`. Using temporary folder: `{temp_folder}`."
        warnings.warn(msg, stacklevel=2)
        return storage, temp_folder

    return storage, None


def _construct_internal_shapes(
    internal_shapes: UserShapeDict | None,
    pipeline: Pipeline,
) -> UserShapeDict | None:
    if internal_shapes is None:
        internal_shapes = {}
    for f in pipeline.functions:
        if f.output_name in internal_shapes:
            continue
        if f.internal_shape is None:
            continue
        for output_name in at_least_tuple(f.output_name):
            internal_shapes[output_name] = f.internal_shape
    if not internal_shapes:
        return None
    return internal_shapes


def _cleanup_run_folder(run_folder: Path) -> None:
    """Remove the run folder and its contents."""
    shutil.rmtree(run_folder, ignore_errors=True)


def _validate_dict_equality(  # pragma: no cover
    name: str,
    new_dict: dict[str, Any],
    old_dict: dict[str, Any],
    resume_validation: Literal["auto", "strict", "skip"],
    *,
    verbose: bool = False,
) -> bool:
    """Validate that two dicts are equal, handling comparison failures.

    Returns True to continue validation, False to stop validation early.
    """
    equal_result = equal_dicts(new_dict, old_dict, verbose=verbose)
    if equal_result is None:
        if resume_validation == "strict":
            msg = (
                f"Cannot compare {name} for equality ({name} may have broken `__eq__` implementations). "
                f"Cannot use `resume=True` with `resume_validation='strict'`. "
                "Use `resume_validation='skip'` if you are certain they are identical."
            )
            raise ValueError(msg)
        assert resume_validation == "auto"
        print(
            f"Could not compare new `{name}` to `{name}` from previous run."
            " Proceeding with `resume=True`, hoping for the best.",
        )
        return False
    if not equal_result:
        msg = f"`{name}` do not match previous run, cannot use `resume=True`."
        raise ValueError(msg)
    return True


def _validate_root_resume_layout(
    name: str,
    new_layout: RaggedLayout,
    old_layouts: dict[str, RaggedLayout],
) -> None:
    if name not in old_layouts:
        msg = f"Ragged layout for `{name}` missing from previous run, cannot use `resume=True`."
        raise ValueError(msg)
    old_layout = old_layouts[name]
    if old_layout.parent_axes != new_layout.parent_axes:
        msg = (
            f"Ragged `parent_axes` for `{name}` do not match previous run"
            f" ({new_layout.parent_axes} vs {old_layout.parent_axes}), cannot use `resume=True`."
        )
        raise ValueError(msg)
    if old_layout.parent_shape != new_layout.parent_shape:
        msg = (
            f"Ragged `parent_shape` for `{name}` do not match previous run"
            f" ({new_layout.parent_shape} vs {old_layout.parent_shape}), cannot use `resume=True`."
        )
        raise ValueError(msg)
    if old_layout.ragged_axis != new_layout.ragged_axis:
        msg = (
            f"Ragged axis for `{name}` does not match previous run"
            f" ({new_layout.ragged_axis!r} vs {old_layout.ragged_axis!r}), cannot use `resume=True`."
        )
        raise ValueError(msg)
    if not np.array_equal(old_layout.offsets, new_layout.offsets):
        msg = f"Ragged `offsets` for `{name}` do not match previous run, cannot use `resume=True`."
        raise ValueError(msg)


def _validate_persisted_resume_layout(
    name: str,
    old_layout: RaggedLayout,
    ragged_meta: dict[str, RaggedArrayMeta],
    known_axis_sizes: dict[str, int],
) -> None:
    if name not in ragged_meta:
        msg = f"Unexpected ragged layout `{name}` in previous run, cannot use `resume=True`."
        raise ValueError(msg)
    meta = ragged_meta[name]
    if old_layout.parent_axes != meta.parent_axes:
        msg = (
            f"Ragged `parent_axes` for `{name}` do not match previous run"
            f" ({meta.parent_axes} vs {old_layout.parent_axes}), cannot use `resume=True`."
        )
        raise ValueError(msg)
    if old_layout.ragged_axis != meta.ragged_axis:
        msg = (
            f"Ragged axis for `{name}` do not match previous run"
            f" ({meta.ragged_axis!r} vs {old_layout.ragged_axis!r}), cannot use `resume=True`."
        )
        raise ValueError(msg)
    for ax, old_dim in zip(old_layout.parent_axes, old_layout.parent_shape):
        if ax in known_axis_sizes and known_axis_sizes[ax] != old_dim:
            msg = (
                f"Ragged `parent_shape` for `{name}` do not match previous run"
                f" along axis `{ax}` ({known_axis_sizes[ax]} vs {old_dim}), cannot use `resume=True`."
            )
            raise ValueError(msg)


def _validate_resume_ragged_layouts(
    old: RunInfo,
    root_layouts: dict[str, RaggedLayout],
    ragged_meta: dict[str, RaggedArrayMeta],
    shapes: dict[OUTPUT_TYPE, ShapeTuple],
    all_axes: dict[str, tuple[str, ...]],
) -> None:
    for name, new_layout in root_layouts.items():
        _validate_root_resume_layout(name, new_layout, old.ragged_layouts)

    known_axis_sizes: dict[str, int] = {
        ax: dim
        for layout in root_layouts.values()
        for ax, dim in zip(layout.parent_axes, layout.parent_shape)
    }
    for shape_key, sh in shapes.items():
        if isinstance(shape_key, tuple) or shape_key in ragged_meta or shape_key not in all_axes:
            continue
        known_axis_sizes.update(
            (ax, size) for ax, size in zip(all_axes[shape_key], sh) if isinstance(size, int)
        )

    for name, old_layout in old.ragged_layouts.items():
        _validate_persisted_resume_layout(name, old_layout, ragged_meta, known_axis_sizes)


def _compare_to_previous_run_info(
    pipeline: Pipeline,
    run_folder: Path,
    inputs: dict[str, Any],
    defaults: dict[str, Any],
    internal_shapes: UserShapeDict | None = None,
    root_layouts: dict[str, RaggedLayout] | None = None,
    ragged_meta: dict[str, RaggedArrayMeta] | None = None,
    resume_validation: Literal["auto", "strict", "skip"] = "auto",
    error_handling: Literal["raise", "continue"] = "raise",
) -> RunInfo | None:  # pragma: no cover
    if not RunInfo.path(run_folder).is_file():
        return None
    try:
        old = RunInfo.load(run_folder)
    except Exception as e:  # noqa: BLE001
        msg = f"Could not load previous run info: {e}, cannot use `resume=True`."
        raise ValueError(msg) from None

    # Validate error_handling mode matches - critical for correct behavior
    if error_handling != old.error_handling:
        msg = (
            f"`error_handling='{error_handling}'` does not match previous run "
            f"(`error_handling='{old.error_handling}'`), cannot use `resume=True`. "
            "Resuming with a different error handling mode could lead to incorrect results."
        )
        raise ValueError(msg)

    # Always validate shapes, mapspecs, and ragged layouts regardless of resume_validation mode
    if internal_shapes != old.internal_shapes:
        msg = "Internal shapes do not match previous run, cannot use `resume=True`."
        raise ValueError(msg)
    if pipeline.mapspecs_as_strings != old.mapspecs_as_strings:
        msg = "`MapSpec`s do not match previous run, cannot use `resume=True`."
        raise ValueError(msg)
    shapes, _masks = map_shapes(pipeline, inputs, internal_shapes)
    if shapes != old.shapes:
        msg = "Shapes do not match previous run, cannot use `resume=True`."
        raise ValueError(msg)
    if root_layouts or old.ragged_layouts:
        _validate_resume_ragged_layouts(
            old,
            root_layouts or {},
            ragged_meta or {},
            shapes,
            pipeline.mapspec_axes,
        )

    # Skip input/default validation if requested
    if resume_validation == "skip":
        return old

    # Validate inputs
    if not _validate_dict_equality("inputs", inputs, old.inputs, resume_validation, verbose=True):
        return old

    # Validate defaults
    _validate_dict_equality("defaults", defaults, old.defaults, resume_validation)
    return old


def _check_inputs(pipeline: Pipeline, inputs: dict[str, Any]) -> None:
    input_dimensions = pipeline.mapspec_dimensions
    for name, value in inputs.items():
        if (dim := input_dimensions.get(name, 0)) > 1 and isinstance(value, list | tuple):
            msg = f"Expected {dim}D `numpy.ndarray` for input `{name}`, got {type(value)}."
            raise ValueError(msg)


def _maybe_str_to_tuple(x: str) -> tuple[str, ...] | str:
    if "," in x:
        return tuple(x.split(","))
    return x


def _maybe_tuple_to_str(x: tuple[str, ...] | str) -> str:
    if isinstance(x, tuple):
        return ",".join(x)
    return x


def _output_path(output_name: str, run_folder: Path) -> Path:
    return run_folder / "outputs" / f"{output_name}.cloudpickle"


def _input_path(input_name: str, run_folder: Path) -> Path:
    return run_folder / "inputs" / f"{input_name}.cloudpickle"


def _defaults_path(run_folder: Path) -> Path:
    return run_folder / "defaults" / "defaults.cloudpickle"


def _ragged_offsets_path(run_folder: Path) -> Path:
    return run_folder / "ragged_offsets.npz"


def _init_array(
    output_name: str,
    shape: ShapeTuple,
    mask: tuple[bool, ...],
    storage_class: type[StorageBase],
    run_folder: Path | None,
) -> StorageBase:
    external_shape = external_shape_from_mask(shape, mask)
    internal_shape = internal_shape_from_mask(shape, mask)
    path = _maybe_array_path(output_name, run_folder)
    return storage_class(path, external_shape, internal_shape, mask)


def _init_arrays(
    output_name: OUTPUT_TYPE,
    shape: ShapeTuple,
    mask: tuple[bool, ...],
    storage_class: type[StorageBase],
    run_folder: Path | None,
) -> list[StorageBase]:
    external_shape = external_shape_from_mask(shape, mask)
    internal_shape = internal_shape_from_mask(shape, mask)
    output_names = at_least_tuple(output_name)
    paths = [_maybe_array_path(name, run_folder) for name in output_names]
    return [storage_class(path, external_shape, internal_shape, mask) for path in paths]


def _maybe_array_path(output_name: str, run_folder: Path | None) -> Path | None:
    if run_folder is None:
        return None
    assert isinstance(output_name, str)
    return run_folder / "outputs" / output_name


def _input_used_in_slurm_executor(
    pipeline: Pipeline,
    input_name: str,
    executor: dict[OUTPUT_TYPE, Executor] | None,
) -> bool:
    if executor is None:
        return False
    from ._run import _executor_for_func

    dependents = pipeline.func_dependents(input_name)
    for output_name in dependents:
        func = pipeline[output_name]
        ex = _executor_for_func(func, executor)
        if is_slurm_executor(ex) and func.resources_scope == "element":
            return True
    return False
