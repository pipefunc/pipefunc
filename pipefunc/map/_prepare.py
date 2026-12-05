from __future__ import annotations

import warnings
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeVar

from pipefunc._pipeline._pydantic import maybe_pydantic_model_to_dict
from pipefunc._utils import at_least_tuple, ensure_output_names_set, is_running_in_ipynb

from ._adaptive_scheduler_slurm_executor import validate_slurm_executor
from ._mapspec import _mapspec_axes_positional, validate_consistent_axes
from ._progress import init_tracker
from ._result import ResultDict
from ._run_info import RunInfo, _construct_internal_shapes
from ._shapes import analyze_pipeline_ragged_meta, normalize_ragged_inputs

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from concurrent.futures import Executor
    from pathlib import Path

    import pydantic

    from pipefunc import PipeFunc, Pipeline
    from pipefunc._pipeline._types import OUTPUT_TYPE
    from pipefunc._widgets.progress_headless import HeadlessProgressTracker
    from pipefunc._widgets.progress_ipywidgets import IPyWidgetsProgressTracker
    from pipefunc._widgets.progress_rich import RichProgressTracker
    from pipefunc.map._types import UserShapeDict

    from ._mapspec import RaggedArrayMeta
    from ._result import StoreType


class Prepared(NamedTuple):
    pipeline: Pipeline
    run_info: RunInfo
    store: dict[str, StoreType]
    outputs: ResultDict
    parallel: bool
    executor: dict[OUTPUT_TYPE, Executor] | None
    chunksizes: int | dict[OUTPUT_TYPE, int | Callable[[int], int] | None] | None
    progress: IPyWidgetsProgressTracker | RichProgressTracker | HeadlessProgressTracker | None


def prepare_run(
    *,
    pipeline: Pipeline,
    inputs: dict[str, Any] | pydantic.BaseModel,
    run_folder: str | Path | None,
    internal_shapes: UserShapeDict | None,
    output_names: OUTPUT_TYPE | Iterable[OUTPUT_TYPE] | None,
    parallel: bool,
    executor: Executor | dict[OUTPUT_TYPE, Executor] | None,
    chunksizes: int | dict[OUTPUT_TYPE, int | Callable[[int], int] | None] | None,
    storage: str | dict[OUTPUT_TYPE, str] | None,
    cleanup: bool | None,
    resume: bool,
    resume_validation: Literal["auto", "strict", "skip"],
    fixed_indices: dict[str, int | slice] | None,
    auto_subpipeline: bool,
    show_progress: bool | Literal["rich", "ipywidgets", "headless"] | None,
    error_handling: Literal["raise", "continue"] = "raise",
    in_async: bool,
) -> Prepared:
    if not parallel and executor:
        msg = "Cannot use an executor without `parallel=True`."
        raise ValueError(msg)
    inputs = maybe_pydantic_model_to_dict(inputs)
    pipeline._validate_scoped_parameters(inputs)
    inputs = pipeline._flatten_scopes(inputs)
    output_names = ensure_output_names_set(output_names)
    if auto_subpipeline or output_names is not None:
        subpipeline = pipeline.subpipeline(set(inputs), output_names)
        subpipeline.cache = pipeline.cache
        pipeline = subpipeline
    executor = _expand_output_name_in_executor(pipeline, executor)
    validate_slurm_executor(executor, in_async)
    _validate_complete_inputs(pipeline, inputs)
    mapspecs = pipeline.mapspecs(ordered=False)
    validate_consistent_axes(mapspecs)
    resolved_internal_shapes = _construct_internal_shapes(internal_shapes, pipeline)
    ragged_meta = analyze_pipeline_ragged_meta(
        pipeline,
        inputs,
        resolved_internal_shapes,
        mapspecs=mapspecs,
    )
    inputs, root_layouts = normalize_ragged_inputs(pipeline, inputs, ragged_meta=ragged_meta)
    _validate_fixed_indices(fixed_indices, inputs, pipeline, ragged_meta=ragged_meta)
    chunksizes = _expand_output_name_in_chunksizes(pipeline, chunksizes)
    run_info = RunInfo.create(
        run_folder,
        pipeline,
        inputs,
        internal_shapes,
        executor=executor,
        storage=_expand_output_name_in_storage(pipeline, storage),
        error_handling=error_handling,
        cleanup=cleanup,
        resume=resume,
        resume_validation=resume_validation,
        _ragged_meta=ragged_meta,
        _root_layouts=root_layouts,
    )
    outputs = ResultDict(_inputs_=run_info.inputs, _pipeline_=pipeline)
    store = run_info.init_store()
    progress = _create_progress_tracker(
        store=store,
        pipeline=pipeline,
        run_folder=run_info.run_folder,
        show_progress=show_progress,
        in_async=in_async,
    )
    if executor is None and _cannot_be_parallelized(pipeline):
        parallel = False
    _check_parallel(parallel, store, executor)
    if parallel and any(func.profile for func in pipeline.functions):
        msg = "`profile=True` is not supported with `parallel=True` using process-based executors."
        warnings.warn(msg, UserWarning, stacklevel=2)
    if not in_async and progress is not None and is_running_in_ipynb():  # pragma: no cover
        # If in_async, the progress is displayed in the `_finalize_run_map_async` function
        progress.display()
    return Prepared(pipeline, run_info, store, outputs, parallel, executor, chunksizes, progress)


def _create_progress_tracker(
    *,
    store: dict[str, StoreType],
    pipeline: Pipeline,
    run_folder: Path | None,
    show_progress: bool | Literal["rich", "ipywidgets", "headless"] | None,
    in_async: bool,
) -> IPyWidgetsProgressTracker | RichProgressTracker | HeadlessProgressTracker | None:
    progress = init_tracker(store, pipeline.sorted_functions, show_progress, in_async)
    if progress is not None:
        return progress
    if in_async and run_folder is not None and show_progress is not False:
        # A headless tracker is needed so the heartbeat writer has a
        # progress_dict to snapshot, even when the user didn't request a
        # visible progress bar.
        return init_tracker(store, pipeline.sorted_functions, "headless", in_async)
    return None


T = TypeVar("T")


def _expand_output_name_in_dict(
    pipeline: Pipeline,
    dct: dict[OUTPUT_TYPE | Literal[""], T],
    which: str,
) -> dict[OUTPUT_TYPE | Literal[""], T]:
    expanded: dict[OUTPUT_TYPE | Literal[""], T] = {}
    for name, value in dct.items():
        if name == "":
            expanded[""] = value
            continue
        # single element of tuple output_name might be provided
        output_name = pipeline[name].output_name
        if output_name in expanded:
            msg = f"{which} for `{output_name=}` is already set."
            raise ValueError(msg)
        expanded[output_name] = value
    return expanded


def _expand_output_name_in_executor(
    pipeline: Pipeline,
    executor: Executor | dict[OUTPUT_TYPE, Executor] | None,
) -> dict[OUTPUT_TYPE, Executor] | None:
    if isinstance(executor, dict):
        return _expand_output_name_in_dict(pipeline, executor, "Executor")
    if executor is not None:
        return {"": executor}
    return None


def _expand_output_name_in_storage(
    pipeline: Pipeline,
    storage: str | dict[OUTPUT_TYPE, str] | None,
) -> dict[OUTPUT_TYPE, str] | str | None:
    if isinstance(storage, dict):
        return _expand_output_name_in_dict(pipeline, storage, "Storage")
    assert storage is None or isinstance(storage, str)
    return storage


def _expand_output_name_in_chunksizes(
    pipeline: Pipeline,
    chunksizes: int | dict[OUTPUT_TYPE, int | Callable[[int], int] | None] | None,
) -> int | dict[OUTPUT_TYPE, int | Callable[[int], int] | None] | None:
    if isinstance(chunksizes, dict):
        return _expand_output_name_in_dict(pipeline, chunksizes, "Chunksize")
    return chunksizes


def _cannot_be_parallelized(pipeline: Pipeline) -> bool:
    return all(f.mapspec is None for f in pipeline.functions) and all(
        len(fs) == 1 for fs in pipeline.topological_generations.function_lists
    )


def _check_parallel(
    parallel: bool,
    store: dict[str, StoreType],
    executor: Executor | dict[OUTPUT_TYPE, Executor] | None,
) -> None:
    if isinstance(executor, dict):
        uses_default_executor: set[str] = set(store.keys()) - {
            n for name in executor for n in at_least_tuple(name)
        }
        for output_name, ex in executor.items():
            names = uses_default_executor if output_name == "" else at_least_tuple(output_name)
            _check_parallel(parallel, {n: store[n] for n in names}, ex)
        return


def _validate_complete_inputs(pipeline: Pipeline, inputs: dict[str, Any]) -> None:
    """Validate that all required inputs are provided.

    Note that `output_name is None` means that all outputs are required!
    This is in contrast to some other functions, where ``None`` means that the
    `pipeline.unique_leaf_node` is used.
    """
    root_args = set(pipeline.topological_generations.root_args)
    inputs_with_defaults = set(inputs) | set(pipeline.defaults)
    if missing := root_args - set(inputs_with_defaults):
        missing_args = ", ".join(missing)
        msg = f"Missing inputs: `{missing_args}`."
        raise ValueError(msg)
    if extra := set(inputs_with_defaults) - root_args:
        extra_args = ", ".join(extra)
        msg = f"Got extra inputs: `{extra_args}` that are not accepted by this pipeline."
        raise ValueError(msg)


def _validate_fixed_ragged_axes(
    fixed_indices: dict[str, int | slice],
    inputs: dict[str, Any],
    pipeline: Pipeline,
    ragged_meta: dict[str, RaggedArrayMeta] | None = None,
) -> dict[str, RaggedArrayMeta]:
    if ragged_meta is None:
        ragged_meta = analyze_pipeline_ragged_meta(pipeline, inputs)
    if not ragged_meta:
        return {}
    ragged_axes = {m.ragged_axis for m in ragged_meta.values()}
    if fixed_ragged := ragged_axes & set(fixed_indices):
        fixed_str = ", ".join(sorted(fixed_ragged))
        msg = f"Cannot fix ragged axis `{fixed_str}` in `fixed_indices`."
        raise ValueError(msg)
    return ragged_meta


def _trim_trailing_none(axes: tuple[str | None, ...]) -> tuple[str | None, ...]:
    end = len(axes)
    while end > 0 and axes[end - 1] is None:
        end -= 1
    return axes[:end]


def _validate_fixed_indices(
    fixed_indices: dict[str, int | slice] | None,
    inputs: dict[str, Any],
    pipeline: Pipeline,
    *,
    ragged_meta: dict[str, RaggedArrayMeta] | None = None,
) -> None:
    if fixed_indices is None:
        return
    ragged_meta = _validate_fixed_ragged_axes(fixed_indices, inputs, pipeline, ragged_meta)
    extra = set(fixed_indices)
    axes = _mapspec_axes_positional(pipeline.mapspecs())
    for parameter, axes_ in axes.items():
        extra.difference_update(ax for ax in axes_ if ax is not None)
        if parameter in inputs:
            param_axes: tuple[str | None, ...] = (
                ragged_meta[parameter].logical_axes
                if parameter in ragged_meta
                else _trim_trailing_none(axes_)
            )
            if not param_axes:
                continue
            key = tuple(
                fixed_indices.get(axis, slice(None)) if axis is not None else slice(None)
                for axis in param_axes
            )
            if len(key) == 1:
                key = key[0]  # type: ignore[assignment]
            try:
                inputs[parameter][key]
            except IndexError as e:
                msg = f"Fixed index `{key}` for parameter `{parameter}` is out of bounds."
                raise IndexError(msg) from e
    if extra:
        msg = f"Got extra `fixed_indices`: `{extra}` that are not accepted by this map."
        raise ValueError(msg)

    reduced_axes = _reduced_axes(pipeline)
    for name, axes_set in reduced_axes.items():
        if reduced := set(axes_set) & set(fixed_indices):
            reduced_str = ", ".join(reduced)
            msg = f"Axis `{reduced_str}` in `{name}` is reduced and cannot be in `fixed_indices`."
            raise ValueError(msg)


def _reduced_axes(pipeline: Pipeline) -> dict[str, set[str]]:
    # TODO: check the overlap between this an `independent_axes_in_mapspecs`.
    # It might be that this function could be used instead.
    reduced_axes: dict[str, set[str]] = defaultdict(set)
    axes = _mapspec_axes_positional(pipeline.mapspecs())
    for name in pipeline.mapspec_names:
        for func in pipeline.functions:
            if _is_parameter_reduced_by_function(func, name):
                reduced_axes[name].update(ax for ax in axes[name] if ax is not None)
            elif _is_parameter_partially_reduced_by_function(func, name):
                _axes = _get_partially_reduced_axes(func, name, axes)
                reduced_axes[name].update(_axes)
    return dict(reduced_axes)


def _is_parameter_reduced_by_function(func: PipeFunc, name: str) -> bool:
    return name in func.parameters and (
        func.mapspec is None or name not in func.mapspec.input_names
    )


def _is_parameter_partially_reduced_by_function(func: PipeFunc, name: str) -> bool:
    if func.mapspec is None or name not in func.mapspec.input_names:
        return False
    spec = next(spec for spec in func.mapspec.inputs if spec.name == name)
    return None in spec.axes


def _get_partially_reduced_axes(
    func: PipeFunc,
    name: str,
    axes: dict[str, tuple[str | None, ...]],
) -> tuple[str, ...]:
    assert func.mapspec is not None
    spec = next(spec for spec in func.mapspec.inputs if spec.name == name)
    return tuple(
        ax for ax, spec_ax in zip(axes[name], spec.axes) if spec_ax is None and ax is not None
    )
