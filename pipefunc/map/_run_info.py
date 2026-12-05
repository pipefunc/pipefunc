from __future__ import annotations

import contextlib
import functools
import json
import os
import shutil
import tempfile
import warnings
from dataclasses import InitVar, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import cloudpickle
import numpy as np

from pipefunc._utils import at_least_tuple, dump, equal_dicts, first, load
from pipefunc._version import __version__
from pipefunc.helpers import FileArray, FileValue

from ._adaptive_scheduler_slurm_executor import is_slurm_executor
from ._mapspec import MapSpec, RaggedArrayMeta, analyze_ragged_mapspecs
from ._ragged import RaggedArray, RaggedLayout
from ._ragged_io import (
    load_ragged_offsets,
    ragged_staging_dir,
    save_ragged_offsets,
)
from ._result import DirectValue
from ._shapes import (
    _coerce_root_ragged_input,
    _map_shapes,
    analyze_pipeline_ragged_meta,
    external_shape_from_mask,
    extract_root_ragged_inputs,
    has_ragged_activity,
    internal_shape_from_mask,
    logical_shape_for_ragged,
    map_shapes,  # noqa: F401
    map_shapes_with_logical,
    normalize_ragged_inputs,
    resolve_ragged_shapes,
    shape_and_mask_from_mapspec,
    shape_is_resolved,
)
from ._storage_array._base import StorageBase, get_storage_class, select_by_mask
from ._storage_array._dict import DictArray
from ._storage_array._file import FileArray as StorageFileArray

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from collections.abc import Set as AbstractSet
    from concurrent.futures import Executor

    from pipefunc import Pipeline
    from pipefunc._pipeline._types import OUTPUT_TYPE

    from ._result import StoreType
    from ._shapes import Shapes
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
    ragged_dependents: dict[str, tuple[str, ...]] = field(default_factory=dict)
    _ephemeral_ragged_errors: dict[str, dict[int, Any]] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )
    _skip_dump: InitVar[bool] = False

    def __post_init__(self, _skip_dump: bool) -> None:
        if self.run_folder is None or _skip_dump:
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
        _ragged_meta: dict[str, RaggedArrayMeta] | None = None,
        _root_layouts: dict[str, RaggedLayout] | None = None,
    ) -> RunInfo:
        resume = _handle_cleanup_deprecation(cleanup, resume, warning=True)
        storage, run_folder = _resolve_storage_and_run_folder(run_folder, storage)
        internal_shapes = _construct_internal_shapes(internal_shapes, pipeline)
        if _ragged_meta is None:
            mapspecs = pipeline.mapspecs(ordered=False)
            ragged_meta = analyze_pipeline_ragged_meta(
                pipeline,
                inputs,
                internal_shapes,
                mapspecs=mapspecs,
            )
            inputs, root_layouts = normalize_ragged_inputs(
                pipeline,
                inputs,
                ragged_meta=ragged_meta,
            )
        else:
            ragged_meta = _ragged_meta
            root_layouts = {} if _root_layouts is None else _root_layouts
        defaults = _normalize_ragged_defaults(pipeline, inputs, ragged_meta)
        old_run_info: RunInfo | None = None
        computed_shapes: Shapes | None = None
        if run_folder is not None:
            if not resume:
                _cleanup_run_folder(run_folder)
            else:
                old_run_info, computed_shapes = _compare_to_previous_run_info(
                    pipeline,
                    run_folder,
                    inputs,
                    defaults,
                    internal_shapes,
                    root_layouts=root_layouts,
                    ragged_meta=ragged_meta,
                    resume_validation=resume_validation,
                    error_handling=error_handling,
                )
        _check_inputs(pipeline, inputs)
        _maybe_inputs_to_disk_for_slurm(
            pipeline,
            inputs,
            run_folder,
            executor,
            ragged_meta=ragged_meta,
        )
        if computed_shapes is None:
            shapes, masks = _map_shapes(
                pipeline,
                inputs,
                internal_shapes,
                ragged_meta=ragged_meta,
            )
        else:
            shapes, masks = computed_shapes
        resolved_shapes = shapes.copy()
        ragged_layouts = dict(root_layouts)
        ragged_dependents: dict[str, tuple[str, ...]] = (
            {
                name: deps
                for name in sorted(_ragged_tracked_outputs(pipeline, ragged_meta))
                if (deps := _ragged_output_dependents(pipeline, name))
            }
            if ragged_meta
            else {}
        )
        if old_run_info is not None:
            _merge_resumed_ragged_state(
                old_run_info,
                resolved_shapes,
                ragged_layouts,
                ragged_dependents,
            )
        run_info = cls(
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
            ragged_dependents=ragged_dependents,
        )
        run_info.__dict__["ragged_meta"] = ragged_meta
        return run_info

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
        store: dict[str, StoreType] = {
            name: _init_array(name, shape, mask, storage_cls, self.run_folder)
            for name, (storage_cls, shape, mask) in _build_mapspec_storage_specs(self).items()
        }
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
        if not self.ragged_layouts and not has_ragged_activity(
            self.mapspecs,
            self.inputs,
            self.defaults,
        ):
            return {}
        unwrapped_inputs = _unwrap_spilled_ragged_inputs(
            self.inputs,
            self.ragged_layouts.keys(),
        )
        root_ragged = extract_root_ragged_inputs(
            set(unwrapped_inputs) | set(self.defaults),
            unwrapped_inputs,
            self.defaults,
        )
        return analyze_ragged_mapspecs(
            self.mapspecs,
            self.internal_shapes,
            produced_names=self.all_output_names,
            root_ragged_inputs=root_ragged,
        )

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
            if f.init
            and f.name not in {"inputs", "defaults", "ragged_layouts", "ragged_dependents"}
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
        if self.ragged_layouts:
            data["ragged_layouts"] = {
                name: layout.to_metadata() for name, layout in self.ragged_layouts.items()
            }
        if self.ragged_dependents:
            data["ragged_dependents"] = {
                k: list(v) for k, v in sorted(self.ragged_dependents.items())
            }
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                dir=path.parent,
                prefix=".run_info.",
                suffix=".json.tmp",
                delete=False,
                encoding="utf-8",
            ) as f:
                tmp_path = Path(f.name)
                json.dump(data, f, indent=4)
                f.flush()
                os.fsync(f.fileno())
            tmp_path.replace(path)
        except BaseException:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
            raise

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
        raw_deps = data.pop("ragged_dependents", {})
        data["ragged_dependents"] = {k: tuple(v) for k, v in raw_deps.items()}
        data["run_folder"] = run_folder_abs
        data["inputs"] = {k: load(v) for k, v in data.pop("input_paths").items()}
        data["defaults"] = load(run_folder_abs / data.pop("defaults_path"))
        return cls(**data, _skip_dump=True)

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
                rebuilt = select_by_mask(mask, old_ext, new_int)
                if self.resolved_shapes[output_name] != rebuilt:
                    self.resolved_shapes[output_name] = rebuilt
                    _update_shape_in_store(rebuilt, mask, store, output_name)
                    has_updated = True
        if self._propagate_ragged_shapes(store):
            has_updated = True
        if has_updated:
            self.dump()

    def _propagate_ragged_shapes(self, store: dict[str, StoreType]) -> bool:
        produced_mapspec_names = {o.name for ms in self.mapspecs for o in ms.outputs}
        root_storage_shapes: dict[str, ShapeTuple] = {}
        root_logical_shapes: dict[str, ShapeTuple] = {}
        current_internal: ShapeDict = {}

        for key, sh in self.resolved_shapes.items():
            if isinstance(key, tuple):
                continue
            current_internal[key] = internal_shape_from_mask(sh, self.shape_masks[key])
            if key not in produced_mapspec_names:
                root_storage_shapes[key] = sh
                if key in self.ragged_meta and key in self.ragged_layouts:
                    root_logical_shapes[key] = logical_shape_for_ragged(
                        self.ragged_meta[key],
                        self.ragged_layouts[key].parent_shape,
                        sh[1:],
                    )
                else:
                    root_logical_shapes[key] = sh

        output_name_mapping = {at_least_tuple(k): k for k in self.shapes}
        new_shapes, _new_masks, _logical = resolve_ragged_shapes(
            self.mapspecs,
            self.ragged_meta,
            current_internal,
            root_storage_shapes=root_storage_shapes,
            root_logical_shapes=root_logical_shapes,
            ragged_layouts=self.ragged_layouts,
            output_name_mapping=output_name_mapping,
        )

        has_updated = False
        for key, new_shape in new_shapes.items():
            if key in self.resolved_shapes and self.resolved_shapes[key] != new_shape:
                self.resolved_shapes[key] = new_shape
                if isinstance(key, str):
                    _update_shape_in_store(new_shape, self.shape_masks[key], store, key)
                has_updated = True
        return has_updated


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
    ragged_meta: Mapping[str, RaggedArrayMeta] | None = None,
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
        is_ragged_input = isinstance(value, RaggedArray) or (
            ragged_meta is not None and input_name in ragged_meta
        )
        if input_name in pipeline.mapspec_names and not is_ragged_input:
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
        if len(storage.internal_shape) == len(internal_shape):
            merged_internal: ShapeTuple = tuple(
                old_d if new_d == "?" and isinstance(old_d, int) else new_d
                for old_d, new_d in zip(storage.internal_shape, internal_shape)
            )
        else:
            merged_internal = storage.internal_shape
        if storage.shape == external_shape and storage.internal_shape == merged_internal:
            return
        storage.shape = external_shape
        storage.internal_shape = merged_internal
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


def _unwrap_spilled_ragged_inputs(
    inputs_dict: dict[str, Any],
    ragged_keys: AbstractSet[str],
) -> dict[str, Any]:
    if not ragged_keys or not any(
        k in ragged_keys and isinstance(v, FileValue) for k, v in inputs_dict.items()
    ):
        return inputs_dict
    return {
        k: (v.load() if k in ragged_keys and isinstance(v, FileValue) else v)
        for k, v in inputs_dict.items()
    }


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
    logical_shapes: Mapping[str, ShapeTuple],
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
    logical_shape = logical_shapes.get(name)
    if logical_shape is None:
        return
    for ax, old_dim in zip(old_layout.parent_axes, old_layout.parent_shape):
        new_dim = logical_shape[meta.logical_axes.index(ax)]
        if isinstance(new_dim, int) and new_dim != old_dim:
            msg = (
                f"Ragged `parent_shape` for `{name}` do not match previous run"
                f" along axis `{ax}` ({new_dim} vs {old_dim}), cannot use `resume=True`."
            )
            raise ValueError(msg)


def _validate_resume_ragged_layouts(
    old: RunInfo,
    root_layouts: dict[str, RaggedLayout],
    ragged_meta: dict[str, RaggedArrayMeta],
    logical_shapes: Mapping[str, ShapeTuple],
) -> None:
    for name, new_layout in root_layouts.items():
        _validate_root_resume_layout(name, new_layout, old.ragged_layouts)

    for name, old_layout in old.ragged_layouts.items():
        _validate_persisted_resume_layout(name, old_layout, ragged_meta, logical_shapes)


def _ragged_output_dependents(pipeline: Pipeline, name: str) -> tuple[str, ...]:
    if name not in pipeline.node_mapping:
        return ()
    node = pipeline.node_mapping[name]
    dependents: set[str] = set()
    for _, succ, edge_data in pipeline.graph.out_edges(node, data=True):
        if name not in at_least_tuple(edge_data.get("arg", ())):
            continue
        dependents.update(at_least_tuple(succ.output_name))
        for dep in pipeline.func_dependents(succ.output_name):
            dependents.update(at_least_tuple(dep))
    dependents.discard(name)
    return tuple(sorted(dependents))


def _ragged_tracked_outputs(
    pipeline: Pipeline,
    ragged_meta: Mapping[str, RaggedArrayMeta],
) -> set[str]:
    tracked = set(ragged_meta)
    for name in ragged_meta:
        if (func := pipeline.output_to_func.get(name)) is not None:
            tracked.update(at_least_tuple(func.output_name))
    return tracked


def _co_produced_siblings(pipeline: Pipeline, old: RunInfo, name: str) -> set[str]:
    siblings: set[str] = set()
    if (func := pipeline.output_to_func.get(name)) is not None:
        siblings.update(at_least_tuple(func.output_name))
    for ms in old.mapspecs:
        if name in ms.output_names:
            siblings.update(ms.output_names)
    siblings.discard(name)
    return siblings


def _build_mapspec_storage_specs(
    old: RunInfo,
) -> dict[str, tuple[type[StorageBase], ShapeTuple, tuple[bool, ...]]]:
    specs: dict[str, tuple[type[StorageBase], ShapeTuple, tuple[bool, ...]]] = {}
    name_mapping = {at_least_tuple(name): name for name in old.shapes}
    for mapspec in old.mapspecs:
        output_name: OUTPUT_TYPE = name_mapping[mapspec.output_names]
        if not mapspec.inputs:
            continue
        storage_cls = old.storage_class(output_name)
        if mapspec.has_ragged and len(mapspec.output_names) > 1:
            for name in mapspec.output_names:
                shape = old.resolved_shapes.get(name, old.resolved_shapes[output_name])
                mask = old.shape_masks.get(name, old.shape_masks[output_name])
                specs[name] = (storage_cls, shape, mask)
        else:
            shape = old.resolved_shapes[output_name]
            mask = old.shape_masks[output_name]
            for name in mapspec.output_names:
                specs[name] = (storage_cls, shape, mask)
    return specs


def _persisted_output_has_data(
    old: RunInfo,
    name: str,
    mapspec_specs: Mapping[str, tuple[type[StorageBase], ShapeTuple, tuple[bool, ...]]],
) -> bool:
    assert old.run_folder is not None
    for ms in old.mapspecs:
        if ms.is_ragged_producer and name in ms.output_names:
            staging_dir = ragged_staging_dir(old.run_folder, ms.output_names)
            if staging_dir.is_dir() and any(staging_dir.glob("*.cloudpickle")):
                return True
    if name not in mapspec_specs:
        return _output_path(name, old.run_folder).is_file()
    storage_cls, shape, mask = mapspec_specs[name]
    folder = _maybe_array_path(name, old.run_folder)
    if folder is None or not folder.exists():
        return False
    if issubclass(storage_cls, DictArray):
        dict_path = folder / "dict_array.cloudpickle"
        return dict_path.is_file() and bool(load(dict_path))
    if not shape_is_resolved(shape):
        return issubclass(storage_cls, StorageFileArray) and any(folder.iterdir())
    arr = _init_array(name, shape, mask, storage_cls, old.run_folder)
    return any(not is_missing for is_missing in arr.mask_linear())


def _validate_resume_unresolved_ragged_dependents(
    pipeline: Pipeline,
    old: RunInfo,
    ragged_meta: Mapping[str, RaggedArrayMeta] | None = None,
) -> None:
    if old.run_folder is None:
        return
    ragged_candidates = (
        set(old.ragged_layouts)
        | set(ragged_meta or {})
        | {name for ms in old.mapspecs if ms.has_ragged for name in ms.ragged_output_names}
    )
    unresolved = [
        name
        for name in sorted(ragged_candidates)
        if name in old.resolved_shapes and not shape_is_resolved(old.resolved_shapes[name])
    ]
    if not unresolved:
        return

    mapspec_specs = _build_mapspec_storage_specs(old)
    has_data_cache: dict[str, bool] = {}

    def _has_data(name: str) -> bool:
        if name not in has_data_cache:
            has_data_cache[name] = _persisted_output_has_data(old, name, mapspec_specs)
        return has_data_cache[name]

    for u in unresolved:
        candidates = set(old.ragged_dependents.get(u, ())) | set(
            _ragged_output_dependents(pipeline, u),
        )
        candidates.discard(u)
        for d in sorted(candidates):
            if _has_data(d):
                msg = (
                    f"Cannot resume run: ragged output {u!r} has an unresolved dynamic shape "
                    f"{old.resolved_shapes[u]} from a previous run, while downstream output {d!r} "
                    "already has persisted results. Resuming could resolve "
                    f"{u!r} without recomputing stale downstream outputs derived from the "
                    "unresolved shape; start a fresh run (`resume=False`) or use a new "
                    "`run_folder`."
                )
                raise ValueError(msg)

        for sib in sorted(_co_produced_siblings(pipeline, old, u)):
            if not _has_data(sib):
                continue
            sib_dependents = (
                set(old.ragged_dependents.get(sib, ()))
                | set(_ragged_output_dependents(pipeline, sib))
            ) - {u, sib}
            for d in sorted(sib_dependents):
                if _has_data(d):
                    msg = (
                        f"Cannot resume run: ragged output {u!r} has an unresolved dynamic shape "
                        f"{old.resolved_shapes[u]} from a previous run, while co-produced sibling "
                        f"{sib!r} and its downstream output {d!r} already have persisted results. "
                        f"Resuming would retry and overwrite {sib!r} without recomputing stale "
                        "downstream outputs; start a fresh run (`resume=False`) or use a new "
                        "`run_folder`."
                    )
                    raise ValueError(msg)


def _merge_resumed_ragged_state(
    old_run_info: RunInfo,
    resolved_shapes: dict[OUTPUT_TYPE, ShapeTuple],
    ragged_layouts: dict[str, RaggedLayout],
    ragged_dependents: dict[str, tuple[str, ...]],
) -> None:
    for name, layout in old_run_info.ragged_layouts.items():
        ragged_layouts.setdefault(name, layout)
    for shape_key, old_shape in old_run_info.resolved_shapes.items():
        if shape_key in resolved_shapes and not shape_is_resolved(resolved_shapes[shape_key]):
            resolved_shapes[shape_key] = old_shape
    for name, old_deps in old_run_info.ragged_dependents.items():
        merged = set(old_deps) | set(ragged_dependents.get(name, ()))
        if merged:
            ragged_dependents[name] = tuple(sorted(merged))


def _compare_to_previous_run_info(
    pipeline: Pipeline,
    run_folder: Path,
    inputs: dict[str, Any],
    defaults: dict[str, Any],
    internal_shapes: UserShapeDict | None = None,
    *,
    root_layouts: dict[str, RaggedLayout] | None = None,
    ragged_meta: dict[str, RaggedArrayMeta] | None = None,
    resume_validation: Literal["auto", "strict", "skip"] = "auto",
    error_handling: Literal["raise", "continue"] = "raise",
) -> tuple[RunInfo | None, Shapes | None]:  # pragma: no cover
    if not RunInfo.path(run_folder).is_file():
        return None, None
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
    computed_shapes, logical_shapes = map_shapes_with_logical(
        pipeline,
        inputs,
        internal_shapes,
        ragged_meta=ragged_meta,
    )
    if computed_shapes.shapes != old.shapes:
        msg = "Shapes do not match previous run, cannot use `resume=True`."
        raise ValueError(msg)
    if root_layouts or old.ragged_layouts:
        _validate_resume_ragged_layouts(
            old,
            root_layouts or {},
            ragged_meta or {},
            logical_shapes,
        )
    _validate_resume_unresolved_ragged_dependents(pipeline, old, ragged_meta)

    # Skip input/default validation if requested
    if resume_validation == "skip":
        return old, computed_shapes

    # Validate inputs (unwrap Slurm-spilled FileValue wrappers for ragged inputs)
    cmp_inputs = _unwrap_spilled_ragged_inputs(
        inputs,
        ragged_meta.keys() if ragged_meta else frozenset(),
    )
    cmp_old_inputs = _unwrap_spilled_ragged_inputs(old.inputs, old.ragged_layouts.keys())
    if not _validate_dict_equality(
        "inputs",
        cmp_inputs,
        cmp_old_inputs,
        resume_validation,
        verbose=True,
    ):
        return old, computed_shapes

    # Validate defaults
    _validate_dict_equality("defaults", defaults, old.defaults, resume_validation)
    return old, computed_shapes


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
    return [
        _init_array(name, shape, mask, storage_class, run_folder)
        for name in at_least_tuple(output_name)
    ]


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
