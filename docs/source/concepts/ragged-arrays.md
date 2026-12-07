---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.3
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# Ragged Arrays (`j*`)

```{contents} ToC
:depth: 2
```

Standard `mapspec` axes assume rectangular N-dimensional arrays. Workflows such
as splitting documents into variable numbers of chunks or detecting a variable
number of objects per image are naturally **ragged**: each parent item produces
a different number of elements.

`pipefunc` supports ragged arrays via the **`*` suffix** on a `mapspec` axis
(e.g. `chunks[i, j*]`) and the {class}`~pipefunc.RaggedArray` container.
Everything left of `j*` is treated as a regular **parent axis**. Internally,
ragged data uses a flat CSR representation (`values` + `int64` `offsets`) so
downstream consumers dispatch across all elements in a single parallel batch.

## Syntax and Core Patterns

```python
import numpy as np
from pipefunc import Pipeline, RaggedArray, pipefunc

@pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
def split_doc(doc: str) -> list[str]:
    return doc.split()

@pipefunc(output_name="emb", mapspec="chunks[i, j*], scale[k] -> emb[i, j*, k]")
def embed(chunks: str, scale: int) -> int:
    return len(chunks) * scale

@pipefunc(output_name="summary", mapspec="emb[i, :, k] -> summary[i, k]")
def summarize(emb: np.ndarray) -> int:
    return int(np.asarray(emb).sum())

pipeline = Pipeline([split_doc, embed, summarize])
results = pipeline.map({"doc": ["hello world", "", "ragged arrays"], "scale": [1, 10]})
chunks: RaggedArray = results["chunks"].output
print(chunks.shape)      # (3, None)
print(chunks.to_list())  # [['hello', 'world'], [], ['ragged', 'arrays']]
```

- **Producer** (`doc[i] -> chunks[i, j*]`): emits one `list`, `tuple`, or
  `>= 1D` `ndarray` per parent (empty rows and zero parents are supported).
- **Consumer** (`chunks[i, j*] -> emb[i, j*]`): maps over every element, with
  optional parent-axis joins (`meta[i]`), zipped ragged inputs sharing the same
  layout, and trailing broadcast axes (`scale[k]`).
- **Reducer** (`emb[i, :] -> summary[i]`): reduces the ragged axis with all
  parent axes named, or re-chunks into a new ragged axis (`e[i, :] -> t[i, n*]`).
- **Whole-array functions**: non-mapped functions and un-indexed parameters
  receive the full {class}`~pipefunc.RaggedArray`.
- **Root ragged inputs**: pass nested lists, an object `ndarray`, or a
  `RaggedArray` (use `RaggedArray.from_nested(data, parent_ndim=2)` for
  multi-parent roots). Ragged roots must be supplied directly in `inputs` (not
  via defaults or bound values), cannot carry trailing axes after `*`, and
  reducer-only `auto_subpipeline` does not accept a `RaggedArray` root.

### What does my function receive?

| Input `mapspec` | Value passed to your function |
|---|---|
| `x[i, j*]` | One scalar/element along the ragged axis |
| `x[i, :]` | `np.ndarray` containing parent `i`'s row (1-D for scalar elements, N-D for array elements; `dtype=object` for Python objects) |
| `emb[i, :, k]` | `np.ndarray` row for parent `i` and broadcast index `k` (1-D for scalar elements, N-D for array elements; `dtype=object` for Python objects) |
| *(no `mapspec` / un-indexed)* | The full {class}`~pipefunc.RaggedArray` |

## `RaggedArray` API and Awkward Array Interop

- **Construction**: `RaggedArray(values, lengths=...)` or
  `RaggedArray.from_nested(data, parent_ndim=1)` (`lengths` and `parent_ndim`
  are keyword-only).
- **Attributes**: `.values`, `.offsets`, `.lengths`, `.parent_shape`, `.shape`
  (`(*parent_shape, None, *trailing)`), `.ndim`, `.dtype`, `.size`.
- **Operations**: `len(arr)` (`parent_shape[0]`), integer indexing `arr[i]` or
  `arr[i, k]` (negative indices supported), `iter(arr)` for single-parent rows
  (raises `NotImplementedError` for multi-parent arrays), `arr.iter_rows()` for
  flat C-order rows at any `parent_ndim`, `arr.to_list()`, `arr.astype(dtype)`,
  `==` (returns a single `bool` for the whole container), and `repr(arr)`.
- **Awkward Array**: convert a **single-parent** `RaggedArray` without a
  built-in dependency using the one-liner below (`astype(int)` applies to
  numeric, non-error outputs; for multi-parent arrays, unflatten with
  `arr.lengths.ravel()` followed by a second `ak.unflatten` along the parent
  axes):

```python
import awkward as ak

emb: RaggedArray = results["emb"].output
ak_emb = ak.unflatten(emb.astype(int).values, emb.lengths)       # single-parent, typed numeric
ak_chunks = ak.unflatten(chunks.values.tolist(), chunks.lengths)  # single-parent, dtype=object
```

## Execution, Persistence, and Error Handling

Ragged pipelines work across all six storage backends (`dict`, `file_array`,
`shared_memory_dict`, `zarr_file_array`, `zarr_memory`, `zarr_shared_memory`), sequential
and parallel executors (thread/process pools), `chunksizes`, `map_async`,
generation and eager scheduling, `cache=True`, progress tracking, `resume=True`,
`load_outputs`, `load_all_outputs`, and `ResultDict.type_cast` (loading
incomplete ragged outputs via `load_outputs` or `load_all_outputs` raises
`ValueError`).

In persisted runs, `RunInfo.shapes` / `RunInfo.resolved_shapes` record storage
coordinates (per-parent row slots for producers, flattened storage coordinates
for consumers), while `<run_folder>/ragged_layouts/<name>.npz` stores the
logical CSR layout. With `error_handling="continue"`, a failed producer parent
occupies a length-1 sentinel row holding its `ErrorSnapshot` (whereas a
successful empty row has length 0), allowing sentinel propagation into
downstream consumers, reducers, and whole-array functions; `resume=True` reuses
recorded error snapshots rather than retrying them.

## Supported Scope and Limitations

### Supported

- Single/multi-parent producers, empty rows, zero parents, equal-length multi-output, mixed `c[i, j*], n[i]`
- Elementwise consumers, equal-layout ragged zip, parent joins, trailing broadcasts, trailing reductions `o[i, j*, :] -> q[i, j*]`
- Full ragged reductions with all parents named (`e[i, :]`, `o[i, :, k]`, `o[i, :, :]`, `mp[i, k, :]`), re-chunking
- Root ragged inputs (nested lists, object `ndarray`, `RaggedArray`), Pydantic nested-list roots, `auto_subpipeline`

### Not yet supported (`NotImplementedError`)

- `fixed_indices` on ragged pipelines
- Leading broadcast axes (`s[k], a[i, j*] -> o[k, i, j*]`) or internal axes after `*`
- Partial parent slices (`a[:, j*]`, `emb[:, :]`, `mp[i, :, :]`) or omitting the ragged group in a ragged consumer output (use `:` for reductions)
- Nested ragged axes (`a[i, j*, k*]`) or multiple ragged groups in one `mapspec`
- Ragged roots with trailing axes, from defaults / bound values, or reducer-only `auto_subpipeline` with `RaggedArray`
- `to_xarray`, `to_dataframe`, `load_xarray`, `load_xarray_dataset`, `load_dataframe`, `adaptive.create_learners`
- `Pipeline.add_mapspec_axis`, callable map-scope `resources` on ragged pipelines, or direct `iter(arr)` on multi-parent `RaggedArray` (use `arr.iter_rows()`)

### Invalid specs and runtime errors (`ValueError` / `TypeError`)

- `internal_shape` on ragged outputs or `internal_shapes=` naming a ragged array (`ValueError`)
- Zero-parent ragged (`c[j*]`), repeated axes on starred arrays (`d[i, j*, i]`), plain `j` mixed with `j*`, non-mapspec ragged source, non-ragged mapspec output, or renaming axes across ragged/non-ragged kinds (`ValueError`)
- Mismatched layouts in one consumer, mismatched multi-output lengths, or non-sequence producer rows (`ValueError` / `TypeError`)
- `resume=True` when a producer layout changes, or `load_outputs` / `load_all_outputs` on incomplete ragged outputs (`ValueError`)
- Not currently provided: `RaggedArray` slicing, Pydantic `RaggedArray` JSON payloads, `to_awkward`
