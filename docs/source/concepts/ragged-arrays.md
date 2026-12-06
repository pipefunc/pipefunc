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
  multi-parent roots).

## `RaggedArray` API and Awkward Array Interop

- **Construction**: `RaggedArray(values, lengths)` or
  `RaggedArray.from_nested(data, parent_ndim=1)`.
- **Attributes**: `.values`, `.offsets`, `.lengths`, `.parent_shape`, `.shape`
  (`(*parent_shape, None, *trailing)`), `.ndim`, `.dtype`, `.size`.
- **Operations**: `len(arr)` (`parent_shape[0]`), integer indexing `arr[i]` or
  `arr[i, k]` (negative indices supported), `iter(arr)` (C-order rows),
  `arr.to_list()`, `arr.astype(dtype)`, `==`, and `repr(arr)`.
- **Awkward Array**: convert without a built-in dependency using the one-liner:

```python
import awkward as ak

emb: RaggedArray = results["emb"].output
ak_emb = ak.unflatten(emb.astype(int).values, emb.lengths)       # typed ndarray
ak_chunks = ak.unflatten(chunks.values.tolist(), chunks.lengths)  # dtype=object
```

## Execution, Persistence, and Error Handling

Ragged pipelines work across all six storage backends (`dict`, `file_array`,
`shared_memory_dict`, `zarr_file_array`, `zarr_memory`, `zarr_shared_memory`), sequential
and parallel executors (thread/process pools), `chunksizes`, `map_async`,
generation and eager scheduling, `cache=True`, progress tracking, `resume=True`,
`load_outputs`, `load_all_outputs`, and `ResultDict.type_cast` (loading
incomplete ragged outputs via `load_outputs` or `load_all_outputs` raises
`ValueError`).

Layouts are persisted under `<run_folder>/ragged_layouts/<name>.npz`. With
`error_handling="continue"`, a failed parent is stored as a length-1 row holding
its `ErrorSnapshot`, allowing sentinel propagation into downstream consumers,
reducers, and whole-array functions.

## Supported Scope and Limitations

| Capability | Status |
|---|---|
| Single/multi-parent producers, empty rows, zero parents, equal-length multi-output, mixed `c[i, j*], n[i]` | Supported |
| Elementwise consumers, equal-layout ragged zip, parent joins, trailing broadcasts, trailing reductions `o[i, j*, :] -> q[i, j*]` | Supported |
| Full ragged reductions with all parents named (`e[i, :]`, `o[i, :, k]`, `o[i, :, :]`, `mp[i, k, :]`), re-chunking | Supported |
| Root ragged inputs (nested lists, object `ndarray`, `RaggedArray`), Pydantic nested-list roots, `auto_subpipeline` | Supported |
| `fixed_indices` on ragged pipelines | `NotImplementedError` |
| `internal_shape` on ragged outputs or `internal_shapes=` naming a ragged array | `ValueError` |
| Leading broadcast axes (`s[k], a[i, j*] -> o[k, i, j*]`) or internal axes after `*` | `NotImplementedError` |
| Partial parent slices (`a[:, j*]`, `emb[:, :]`, `mp[i, :, :]`) or reduced ragged input in a ragged consumer | `NotImplementedError` |
| Nested ragged axes (`a[i, j*, k*]`) or multiple ragged groups in one `mapspec` | `NotImplementedError` |
| Zero-parent ragged (`c[j*]`), repeated axes on starred arrays (`d[i, j*, i]`), plain `j` mixed with `j*`, or non-mapspec ragged source or non-ragged mapspec output | `ValueError` |
| Ragged roots with trailing axes, from defaults / bound values, or reducer-only `auto_subpipeline` with `RaggedArray` | `NotImplementedError` |
| Mismatched layouts in one consumer, mismatched multi-output lengths, non-sequence producer rows | `ValueError` / `TypeError` |
| `to_xarray`, `to_dataframe`, `load_xarray`, `load_xarray_dataset`, `load_dataframe`, `adaptive.create_learners` | `NotImplementedError` |
| `Pipeline.add_mapspec_axis` or callable map-scope `resources` on ragged pipelines | `NotImplementedError` |
| `resume=True` when a producer layout changes, or `load_outputs` / `load_all_outputs` on incomplete ragged outputs | `ValueError` |
| `RaggedArray` slicing, Pydantic `RaggedArray` JSON payloads, `to_awkward` | Not currently provided |
