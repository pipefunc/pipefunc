"""pipefunc.map: Modules that handle MapSpecs and its runs."""

from contextlib import suppress as _suppress

from ._load import load_all_outputs, load_dataframe, load_outputs, load_xarray_dataset
from ._mapspec import MapSpec
from ._ragged import RaggedArray
from ._run import run_map, run_map_async
from ._run_info import RunInfo
from ._storage_array._base import StorageBase, register_storage, storage_registry
from ._storage_array._chunked_file import ChunkedFileArray
from ._storage_array._dict import DictArray, SharedMemoryDictArray
from ._storage_array._file import FileArray

__all__ = [
    "ChunkedFileArray",
    "DictArray",
    "FileArray",
    "MapSpec",
    "RaggedArray",
    "RunInfo",
    "SharedMemoryDictArray",
    "StorageBase",
    "load_all_outputs",
    "load_dataframe",
    "load_outputs",
    "load_xarray_dataset",
    "register_storage",
    "run_map",
    "run_map_async",
    "storage_registry",
]

with _suppress(ImportError):
    import warnings

    # Suppress google-crc32c pure-python fallback warning (via zarr → numcodecs)
    warnings.filterwarnings("ignore", message=".*google-crc32c.*", category=RuntimeWarning)

    from ._storage_array._zarr import ZarrFileArray, ZarrMemoryArray, ZarrSharedMemoryArray

    __all__ += ["ZarrFileArray", "ZarrMemoryArray", "ZarrSharedMemoryArray"]
