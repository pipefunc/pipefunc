from __future__ import annotations

import functools
import json
import os
import shutil
import stat
import tempfile
import time
import warnings
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn

import cloudpickle
import numpy as np

from pipefunc._utils import at_least_tuple, dump, equal_dicts, first, load
from pipefunc._version import __version__
from pipefunc.helpers import FileArray, FileValue

from ._adaptive_scheduler_slurm_executor import is_slurm_executor
from ._mapspec import MapSpec
from ._ragged import RaggedArray, RaggedLayout, ragged_info
from ._result import DirectValue
from ._shapes import (
    external_shape_from_mask,
    internal_shape_from_mask,
    map_shapes,
    shape_and_mask_from_mapspec,
    shape_is_resolved,
)
from ._storage_array._base import StorageBase, get_storage_class

if TYPE_CHECKING:
    from concurrent.futures import Executor
    from io import TextIOWrapper

    from pipefunc import Pipeline
    from pipefunc._pipeline._types import OUTPUT_TYPE

    from ._ragged import RaggedInfo
    from ._result import StoreType
    from ._types import ShapeDict, ShapeTuple, UserShapeDict


_EMPTY_RAGGED: dict[str, RaggedInfo] = {}
_EMPTY_LAYOUTS: dict[str, RaggedLayout] = {}


class _RunInfoRaggedState:
    ragged: dict[str, RaggedInfo] = _EMPTY_RAGGED
    ragged_layouts: dict[str, RaggedLayout] = _EMPTY_LAYOUTS
    _defer_init_dump: bool = False


@dataclass(frozen=True, eq=True)
class RunInfo(_RunInfoRaggedState):
    """Information about a ``pipeline.map()`` run.

    The data in this class is immutable, except for ``resolved_shapes`` which
    is updated as new shapes are resolved.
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
        has_ragged = pipeline._has_ragged_mapspecs
        layouts = old_layouts = _EMPTY_LAYOUTS
        if has_ragged:
            inputs, layouts, ragged = _normalize_ragged_inputs(pipeline, inputs)
        if run_folder is not None:
            if not resume:
                _cleanup_run_folder(run_folder)
            else:
                old_layouts = _compare_to_previous_run_info(
                    pipeline,
                    run_folder,
                    inputs,
                    internal_shapes,
                    resume_validation,
                    error_handling,
                    layouts,
                )
                if old_layouts:
                    layouts = {**old_layouts, **layouts}
        _check_inputs(pipeline, inputs)
        _maybe_inputs_to_disk_for_slurm(pipeline, inputs, run_folder, executor)
        shapes, masks = map_shapes(pipeline, inputs, internal_shapes)
        if has_ragged and old_layouts:
            for name, shape in shapes.items():
                _check_ragged_parent_shape(name, shape, masks[name], ragged, old_layouts)
        resolved_shapes = shapes.copy()
        run_info = cls(
            inputs=inputs,
            defaults=pipeline.defaults,
            all_output_names=pipeline.all_output_names,
            shapes=shapes,
            resolved_shapes=resolved_shapes,
            internal_shapes=internal_shapes,
            shape_masks=masks,
            mapspecs_as_strings=pipeline.mapspecs_as_strings,
            run_folder=None if has_ragged else run_folder,
            storage=storage,
            error_handling=error_handling,
        )
        if has_ragged:
            object.__setattr__(run_info, "ragged", ragged)
            object.__setattr__(run_info, "ragged_layouts", layouts)
            if old_layouts:
                run_info._resolve_unresolved(None)
            if run_folder is not None:
                object.__setattr__(run_info, "run_folder", run_folder)
                if run_info._has_unresolved_ragged_parent(old_layouts):
                    object.__setattr__(run_info, "_defer_init_dump", True)
                else:
                    run_info.__post_init__()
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
        store: dict[str, StoreType] = {}
        name_mapping = {at_least_tuple(name): name for name in self.shapes}
        # Initialize StorageBase instances for each map spec output
        for mapspec in self.mapspecs:
            # `mapspec.output_names` is always tuple, even for single output
            output_name: OUTPUT_TYPE = name_mapping[mapspec.output_names]
            if mapspec.inputs:
                shape = self.resolved_shapes[output_name]
                mask = self.shape_masks[output_name]
                arrays = _init_arrays(
                    output_name,
                    shape,
                    mask,
                    self.storage_class(output_name),
                    self.run_folder,
                )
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

    def dump(self) -> None:
        """Dump the RunInfo to a file."""
        if self.run_folder is None:
            return
        path = self.path(self.run_folder)
        directory = path.parent
        directory.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        del data["inputs"]  # Cannot serialize inputs
        del data["defaults"]  # or defaults
        for name, layout in self.ragged_layouts.items():
            lp = self.run_folder / "ragged_layouts" / f"{name}.npz"
            if not lp.exists():
                layout.save(lp)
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
        existing_mode = None
        with suppress(FileNotFoundError):
            existing_mode = stat.S_IMODE(path.stat().st_mode)
        tmp_path = directory / f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp"
        tmp_file: TextIOWrapper | int
        if existing_mode is None:
            tmp_file = tmp_path.open("x")
        else:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            tmp_file = os.open(tmp_path, flags, existing_mode)
        try:
            with os.fdopen(tmp_file, "w") if isinstance(tmp_file, int) else tmp_file as f:
                if existing_mode is not None:
                    tmp_path.chmod(existing_mode)  # Restore bits masked by the umask.
                json.dump(data, f, indent=4)
            tmp_path.replace(path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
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
        data["run_folder"] = run_folder_abs
        data["inputs"] = {k: load(v) for k, v in data.pop("input_paths").items()}
        data["defaults"] = load(run_folder_abs / data.pop("defaults_path"))
        run_info = cls(**data)
        if any("*" in ms for ms in run_info.mapspecs_as_strings):
            object.__setattr__(run_info, "ragged", ragged_info(run_info.mapspecs))
            layouts = {
                lp.stem: RaggedLayout.load(lp)
                for lp in sorted((run_folder_abs / "ragged_layouts").glob("*.npz"))
            }
            object.__setattr__(run_info, "ragged_layouts", layouts)
        return run_info

    @staticmethod
    def path(run_folder: str | Path) -> Path:
        return Path(run_folder) / "run_info.json"

    def resolve_downstream_shapes(
        self,
        output_name: str,
        store: dict[str, StoreType],
        output: Any | None = None,
        shape: tuple[int, ...] | None = None,
    ) -> None:
        if output_name not in self.resolved_shapes:
            return
        if shape_is_resolved(self.resolved_shapes[output_name]):
            return
        if output is not None:
            assert shape is None
            shape = np.shape(output)
        assert shape is not None
        self._resolve_unresolved(store, resolved=(output_name, shape))

    def register_ragged_layout(
        self,
        name: str,
        layout: RaggedLayout,
        store: dict[str, StoreType],
    ) -> None:
        existed = name in self.ragged_layouts
        self.ragged_layouts[name] = layout
        self._resolve_unresolved(store, force_dump=not existed)

    def _has_unresolved_ragged_parent(self, layouts: dict[str, RaggedLayout]) -> bool:
        return any(
            not shape_is_resolved(self.resolved_shapes[name])
            for name, rinfo in self.ragged.items()
            if rinfo.rows and rinfo.source in layouts
        )

    def _resolve_unresolved(
        self,
        store: dict[str, StoreType] | None,
        *,
        resolved: tuple[str, tuple[int, ...]] | None = None,
        force_dump: bool = False,
    ) -> None:
        internal: ShapeDict = {
            k: internal_shape_from_mask(s, self.shape_masks[k])
            for k, s in self.resolved_shapes.items()
            if not isinstance(k, tuple)
        }
        if resolved is not None:
            out_name, out_shape = resolved
            internal[out_name] = internal_shape_from_mask(out_shape, self.shape_masks[out_name])
        # RunInfo.mapspecs is topologically ordered
        mapspecs = {name: mapspec for mapspec in self.mapspecs for name in mapspec.output_names}
        ragged = (self.ragged, self.ragged_layouts) if self.ragged else None
        shapes = self.resolved_shapes.copy()
        updates: list[tuple[OUTPUT_TYPE, ShapeTuple, tuple[bool, ...]]] = []
        for name, _shape in shapes.items():
            if not shape_is_resolved(_shape):
                mapspec = mapspecs[first(name)]
                new_shape, mask = shape_and_mask_from_mapspec(mapspec, shapes, internal, ragged)
                assert mask == self.shape_masks[name]
                _check_ragged_parent_shape(name, new_shape, mask, self.ragged, self.ragged_layouts)
                shapes[name] = new_shape
                updates.append((name, new_shape, mask))
                if not isinstance(name, tuple):
                    internal[name] = internal_shape_from_mask(new_shape, mask)
        has_updated = force_dump
        for name, new_shape, mask in updates:
            self.resolved_shapes[name] = new_shape
            if shape_is_resolved(new_shape):
                has_updated = True
            if store is not None and not isinstance(name, tuple):
                _update_shape_in_store(new_shape, mask, store, name)
        if self._defer_init_dump:
            if not self._has_unresolved_ragged_parent(self.ragged_layouts):
                object.__setattr__(self, "_defer_init_dump", False)
                self.__post_init__()
        elif has_updated:
            self.dump()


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
        if isinstance(value, RaggedArray):
            continue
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
        assert len(storage.shape) == len(external_shape)
        storage.shape = external_shape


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


def _compare_to_previous_run_info(
    pipeline: Pipeline,
    run_folder: Path,
    inputs: dict[str, Any],
    internal_shapes: UserShapeDict | None = None,
    resume_validation: Literal["auto", "strict", "skip"] = "auto",
    error_handling: Literal["raise", "continue"] = "raise",
    ragged_layouts: dict[str, RaggedLayout] | None = None,
) -> dict[str, RaggedLayout]:  # pragma: no cover
    if not RunInfo.path(run_folder).is_file():
        return {}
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

    # Always validate shapes and mapspecs regardless of resume_validation mode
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
    if ragged_layouts:
        for name, layout in ragged_layouts.items():
            if old.ragged_layouts.get(name) != layout:
                msg = f"Ragged layout for `{name}` does not match previous run, cannot use `resume=True`."
                raise ValueError(msg)

    # Skip input/default validation if requested
    if resume_validation == "skip":
        return old.ragged_layouts

    # Validate inputs
    if not _validate_dict_equality("inputs", inputs, old.inputs, resume_validation, verbose=True):
        return old.ragged_layouts

    # Validate defaults
    _validate_dict_equality("defaults", pipeline.defaults, old.defaults, resume_validation)
    return old.ragged_layouts


def _check_ragged_parent_shape(
    name: OUTPUT_TYPE,
    shape: ShapeTuple,
    mask: tuple[bool, ...],
    ragged: dict[str, RaggedInfo],
    layouts: dict[str, RaggedLayout],
) -> None:
    if isinstance(name, tuple) or (rinfo := ragged.get(name)) is None or not rinfo.rows:
        return
    if (prev := layouts.get(rinfo.source)) is None:
        return
    ext = external_shape_from_mask(shape, mask)
    if len(ext) != len(prev.parent_shape) or any(
        d not in ("?", p) for d, p in zip(ext, prev.parent_shape)
    ):
        msg = (
            f"The ragged layout of `{rinfo.source}` changed since the previous run; "
            "use `resume=False`."
        )
        raise ValueError(msg)


def _raise_non_starred_ragged(name: str) -> NoReturn:
    msg = (
        f"Passing `RaggedArray` for non-starred mapspec input `{name}` "
        "(e.g. reducer-only subpipeline) is not supported."
    )
    raise NotImplementedError(msg)


def _normalize_ragged_inputs(
    pipeline: Pipeline,
    inputs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, RaggedLayout], dict[str, RaggedInfo]]:
    mapspecs = pipeline.mapspecs()
    info = ragged_info(mapspecs)
    for name, value in inputs.items():
        if isinstance(value, RaggedArray) and name in pipeline.mapspec_names and name not in info:
            _raise_non_starred_ragged(name)
    for spec in mapspecs:
        for x in spec.inputs:
            if (
                x.ragged_axis is not None
                and x.name not in pipeline.all_output_names
                and x.ragged_axis != x.rank - 1
            ):
                msg = f"Root ragged input `{x.name}` cannot have trailing axes (`{x}`)."
                raise NotImplementedError(msg)
    normalized = dict(inputs)
    layouts: dict[str, RaggedLayout] = {}
    for name, item in info.items():
        if name in pipeline.all_output_names:
            continue
        if name not in normalized:
            msg = (
                f"Ragged root input `{name}` must be provided in `inputs` "
                "(defaults and bound values are not supported)."
            )
            raise NotImplementedError(msg)
        arr = RaggedArray.from_nested(normalized[name], parent_ndim=item.n_parents)
        normalized[name] = arr
        layouts[name] = arr.layout
    return normalized, layouts, info


def _check_inputs(pipeline: Pipeline, inputs: dict[str, Any]) -> None:
    input_dimensions = pipeline.mapspec_dimensions
    for name, value in inputs.items():
        if (dim := input_dimensions.get(name, 0)) > 1 and isinstance(value, list | tuple):
            msg = f"Expected {dim}D `numpy.ndarray` for input `{name}`, got {type(value)}."
            raise ValueError(msg)
        if dim and isinstance(value, RaggedArray) and not pipeline._has_ragged_mapspecs:
            _raise_non_starred_ragged(name)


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
    paths = [_maybe_array_path(output_name, run_folder) for output_name in output_names]  # type: ignore[misc]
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
