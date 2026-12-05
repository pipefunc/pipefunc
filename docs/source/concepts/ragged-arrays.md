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

Standard `mapspec` axes assume rectangular N-dimensional arrays where every row
along an axis has the same length. Many real workflows are naturally **ragged**
(variable-length per parent item): splitting documents into variable numbers of
chunks, detecting a variable number of objects per image, or generating variable
numbers of candidate solutions per prompt.

`pipefunc` provides first-class support for ragged arrays using the **`*` suffix**
on a `mapspec` axis (for example `chunks[i, j*]`) together with the
{class}`~pipefunc.RaggedArray` container.

## Syntax: Marking a Ragged Axis (`j*`)

Append `*` to an axis name in a `mapspec` to mark it as ragged:

```python
"doc[i] -> chunks[i, j*]"
```

- **`i`** is a regular **parent axis** (known shape from input `doc`).
- **`j*`** is a **ragged axis** whose length can differ for every parent element `i`.
- A function whose output introduces `j*` is a **ragged producer**.
- A function that maps element-wise over `j*` (`chunks[i, j*] -> emb[i, j*]`) is a **ragged consumer**.
- A function that slices `j*` with `:` (`emb[i, :] -> summary[i]`) is a **ragged reducer**.

Internally, `pipefunc` stores ragged data in flat Compressed Sparse Row (CSR)
form: a flat 1D data buffer of length `total = sum(lengths)` paired with an
`int64` `offsets` array of length `n_parents + 1`. Downstream consumers dispatch
across all `total` elements in a single parallel batch, so work stays balanced
even when row lengths vary dramatically.

## Core Patterns

### Producer, Consumer, and Reducer

```python
import numpy as np
from pipefunc import Pipeline, RaggedArray, pipefunc

@pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
def split_doc(doc: str) -> list[str]:
    return doc.split()

@pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
def embed_chunk(chunks: str) -> int:
    return len(chunks)

@pipefunc(output_name="summary", mapspec="emb[i, :] -> summary[i]")
def summarize(emb: np.ndarray) -> int:
    return int(np.sum(emb))

pipeline = Pipeline([split_doc, embed_chunk, summarize])
results = pipeline.map({"doc": ["hello world", "", "pipefunc ragged arrays"]})

chunks: RaggedArray = results["chunks"].output
print(chunks.shape)        # (3, None)
print(chunks.to_list())    # [['hello', 'world'], [], ['pipefunc', 'ragged', 'arrays']]
print(results["emb"].output.to_list())   # [[5, 5], [], [8, 6, 6]]
print(results["summary"].output)         # [10 0 20]
```

### Multi-Output Ragged Producers

A ragged producer can emit multiple ragged outputs with matching per-parent
lengths, or mix ragged outputs with parent-level regular outputs:

```python
# Matching ragged outputs (mismatched lengths raise ValueError)
@pipefunc(
    output_name=("chunks", "scores"),
    mapspec="doc[i] -> chunks[i, j*], scores[i, j*]",
)
def split_and_score(doc: str) -> tuple[list[str], list[int]]:
    words = doc.split()
    return words, [len(w) for w in words]

# Mixed ragged + regular parent-level output
@pipefunc(
    output_name=("chunks", "count"),
    mapspec="doc[i] -> chunks[i, j*], count[i]",
)
def split_and_count(doc: str) -> tuple[list[str], int]:
    words = doc.split()
    return words, len(words)
```

### Parent-Axis Joins, Broadcast Axes, and Consumer `internal_shape`

Ragged consumers can combine ragged inputs with regular parent-level inputs,
broadcast against extra regular axes (in any axis order), and emit fixed or
dynamic regular internal axes via `internal_shape`:

```python
# Parent-axis join: `meta[i]` aligns with each chunk of `doc[i]`
@pipefunc(output_name="tagged", mapspec="chunks[i, j*], meta[i] -> tagged[i, j*]")
def tag(chunks: str, meta: str) -> str:
    return f"{meta}:{chunks}"

# Extra broadcast axis `k` (also supports `prompt[k], chunks[i, j*] -> resp[k, i, j*]`)
@pipefunc(output_name="resp", mapspec="chunks[i, j*], prompt[k] -> resp[i, j*, k]")
def apply_prompt(chunks: str, prompt: str) -> str:
    return f"{prompt}({chunks})"

# Reduce along the ragged axis while keeping broadcast axis `k`
@pipefunc(output_name="counts", mapspec="resp[i, :, k] -> counts[i, k]")
def count_resps(resp: np.ndarray) -> int:
    return len(resp)

# Regular internal_shape on a ragged consumer (fixed `(3,)` or dynamic `("?",)`)
@pipefunc(output_name="vec", mapspec="chunks[i, j*] -> vec[i, j*, d]", internal_shape=(3,))
def embed_vec(chunks: str) -> np.ndarray:
    n = len(chunks)
    return np.array([n, n + 1, n + 2])
```

### Multi-Parent Ragged Arrays and Partial Slices

A ragged axis can belong to multiple regular parent axes (for example
`x[a, b] -> y[a, b, j*]`). Slicing all parent axes beyond the first produces a
sub-{class}`~pipefunc.RaggedArray`, while slicing only the ragged axis produces
a regular 1D array per `(a, b)` parent:

```python
@pipefunc(output_name="y", mapspec="x[a, b] -> y[a, b, j*]")
def expand(x: int) -> list[int]:
    return list(range(x))

# Full reduction over j* -> receives 1D np.ndarray for each (a, b)
@pipefunc(output_name="s", mapspec="y[a, b, :] -> s[a, b]")
def row_sum(y: np.ndarray) -> int:
    return int(np.sum(y))

# Partial slice over b and j* -> receives a sub-RaggedArray for each `a`
@pipefunc(output_name="sub_total", mapspec="y[a, :, :] -> sub_total[a]")
def slice_total(y: RaggedArray) -> int:
    return y.total
```

A downstream function without a `mapspec` receives the entire
{class}`~pipefunc.RaggedArray` directly (and `pipefunc`'s type-annotation
validator accepts `RaggedArray` annotations on such inputs).

## The `RaggedArray` API

{class}`~pipefunc.RaggedArray` is exported from both `pipefunc` and
`pipefunc.map`.

```python
import numpy as np
from pipefunc import RaggedArray

ra = RaggedArray.from_lists([[10, 20], [], [30, 40, 50]])

ra.shape          # (3, None)
ra.parent_shape   # (3,)
ra.parent_axes    # ('i',)
ra.ragged_axis    # 'j'
ra.total          # 5
ra.lengths        # array([2, 0, 3])
ra.offsets        # array([0, 2, 2, 5])
len(ra)           # 3

# Indexing & slicing
ra[0]             # array([10, 20], dtype=object)
ra[-1]            # array([30, 40, 50], dtype=object)
ra[0, 1]          # 20
ra[2, 1:]         # array([40, 50], dtype=object)
ra[1:]            # RaggedArray(shape=(2, None), total=3, lengths=[0, 3], dtype=object)
ra[:, :1]         # RaggedArray(shape=(3, None), total=2, lengths=[1, 0, 1], dtype=object)

# Iteration & conversions
list(ra)          # list of 1D arrays per parent
ra.to_list()      # [[10, 20], [], [30, 40, 50]]
ra.astype(np.int64)
```

For multi-parent data, use `RaggedArray.from_nested(nested, parent_axes=("a", "b"), ragged_axis="j")`.

- **`ResultDict.type_cast()`**: automatically casts `RaggedArray` outputs from
  `object` dtype to concrete NumPy dtypes (for example `int64` or `float64`)
  alongside regular outputs.
- **Awkward Array interop**: call `ra.to_awkward()` to convert a `RaggedArray`
  into an [`awkward.Array`](https://awkward-array.org/) (requires the optional
  `awkward` package).

## Root Ragged Inputs

You do not need a producer function in the pipeline to work with ragged data.
Any pipeline input indexed with `j*` accepts either a nested Python list-of-lists
or an explicit {class}`~pipefunc.RaggedArray` (including via function defaults):

```python
@pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
def double(chunks: int) -> int:
    return chunks * 2

pipeline = Pipeline([double])

# Nested Python lists
r1 = pipeline.map({"chunks": [[1, 2], [], [3, 4, 5]]})

# Explicit RaggedArray
r2 = pipeline.map({"chunks": RaggedArray.from_lists([[1, 2], [], [3, 4, 5]])})
```

## Empty Rows and `error_handling="continue"`

Ragged rows can legitimately be empty (`[]`), including the degenerate case
where **every** row is empty (`total == 0`).

- **Legitimate empty rows**: consumers skip element-wise calls for empty rows
  (producing empty output rows `[]`), while reducers **still execute** on an
  empty NumPy array (for example `np.array([], dtype=object)`), so
  `summarize(np.array([]))` returns `0`.
- **Failed parent rows with `error_handling="continue"`**: if a ragged producer
  raises an exception on parent `i`, `pipefunc` records an
  {class}`~pipefunc.exceptions.ErrorSnapshot` in a dedicated 1-slot sentinel
  for that parent (`layout.error_parents`, `ra.contains_error`). Downstream
  ragged consumers and reducers automatically propagate
  {class}`~pipefunc.exceptions.PropagatedErrorSnapshot` for failed parents
  while continuing to evaluate valid parents—including legitimate empty rows
  `[]`—without confusing errors with empty data.
- **All-error ragged consumers with dynamic `internal_shape="?"`**: if every
  selected call of a ragged consumer with dynamic `internal_shape="?"` fails
  under `error_handling="continue"`, its true internal width is not yet known.
  `pipefunc` keeps the `"?"` dimension unresolved on disk and writes no slots
  to storage so a subsequent `resume=True` on a succeeding slice can discover
  the true width without guessing. Within the active run, live results (when
  `return_results=True`) and downstream consumers, reducers, and non-mapspec
  steps still see the errors immediately and propagate
  {class}`~pipefunc.exceptions.PropagatedErrorSnapshot`. Reloading an
  unresolved all-error output from disk with {func}`~pipefunc.map.load_outputs`
  or {func}`~pipefunc.map.load_all_outputs` returns an empty masked
  {class}`~pipefunc.RaggedArray` (and `status_from_run_folder()` reports the
  output as pending / `0%`). If any downstream output already persisted results
  derived from an unresolved dynamic ragged output (whether
  {class}`~pipefunc.exceptions.PropagatedErrorSnapshot` entries from a failing
  slice or values computed from an empty-row placeholder slice), `resume=True`
  raises a `ValueError` rather than resolving the upstream output while leaving
  stale downstream results on disk—start a fresh run (`resume=False`) or use a
  new `run_folder`. The same applies when a multi-output function leaves one
  ragged output unresolved while a co-produced sibling output and a downstream
  consumer of that sibling both already have persisted results, since retrying
  the function would overwrite the sibling without recomputing its stale
  downstream outputs.

## Storage, Persistence, and `resume=True`

Ragged arrays work across:

- **All runners**: `pipeline.map` (`scheduling_strategy="generation"` and `"eager"`),
  `pipeline.map_async` (both strategies), `run_map`, and `run_map_async`.
- **All executors**: sequential (`parallel=False`), `ThreadPoolExecutor`, and
  `ProcessPoolExecutor`.
- **All storage backends**: `"dict"`, `"file_array"`, `"shared_memory_dict"`,
  `"zarr_file_array"`, `"zarr_memory"`, and `"zarr_shared_memory"` (including
  empty `total == 0` arrays).
- **Disk loading**: with `run_folder=...` and `return_results=False`, call
  {func}`~pipefunc.map.load_outputs` or {func}`~pipefunc.map.load_all_outputs`
  to reconstruct {class}`~pipefunc.RaggedArray` objects from disk.

When `run_folder` is provided, `pipefunc` stores CSR layout metadata in
`run_info.json` and the `offsets` arrays in `ragged_offsets.npz`. Passing
`resume=True` reloads existing ragged layouts, skips already-completed consumer
elements, and raises a `ValueError` if a resumed run attempts to reuse stale
disk data with a mismatched layout, mismatched row lengths, expanded
`fixed_indices` on an already-persisted partial ragged output, or persisted
downstream results of an unresolved dynamic ragged output.

## `xarray` and DataFrame Export

Ragged outputs integrate with {meth}`~pipefunc.map.ResultDict.to_xarray`,
{meth}`~pipefunc.map.ResultDict.to_dataframe`,
{func}`~pipefunc.map.load_xarray_dataset`, and
{func}`~pipefunc.map.load_dataframe` (supporting both `backend="pandas"` and
`backend="polars"`).

- **Composite xarray dimension**: a ragged output `chunks[i, j*]` is
  represented on a composite dimension named `i:j*` (or `a:b:j*` for
  multi-parent arrays) with a MultiIndex coordinate pairing the parent
  coordinate values and the per-parent ragged index `0 .. len_p - 1`.
  Independent ragged outputs with distinct CSR layouts on the same axis
  spelling automatically receive distinct composite dimensions (such as `i:j*`
  and `i:j*#2`) and join relationally on their shared parent positions.
- **No Cartesian-product blowup in DataFrames**: when a pipeline mixes ragged
  variables (on `i:j*`, length `total`) with parent-level variables (on `i`,
  length `N`), naive `ds.to_dataframe()` would compute a Cartesian product of
  `total * N` rows. Instead, `pipefunc` normalizes ragged and regular variable
  groups separately and performs an outer relational join on exact parent axis
  positions:
  - When all parents are non-empty, the DataFrame has exactly `total` rows
    (multiplied by any extra broadcast/internal axes).
  - When some parents have empty ragged rows (`[]`) alongside parent-level
    variables (such as `summary[i]`), empty parents are preserved as rows with
    their parent-level values intact and null (`NaN` / `None`) in ragged
    columns (`total + n_empty_parents` rows total).

```python
ds = results.to_xarray()
print(ds["emb"].dims)          # ('i:j*',)
print(ds["summary"].dims)      # ('i',)

df_pd = results.to_dataframe(backend="pandas")
df_pl = results.to_dataframe(backend="polars")
```

## V1 Limitations

The following patterns are explicitly rejected in V1 with a `ValueError`,
`TypeError`, or `NotImplementedError`:

- **At most one ragged axis per array** (`x[i, j*, k*]` is rejected) and
  **at most one distinct ragged axis per `MapSpec`** (`a[i, j*] -> b[i, k*]`
  and `doc[i] -> a[i, j*], b[i, k*]` are rejected). Separate pipeline steps may
  introduce different ragged axes (for example `a[i, j*]` and `b[i, k*]`).
- **At least one regular parent axis is required, and parent axes must precede
  `j*`** (`... -> x[j*]`, `x[j*] -> y[j*]`, and `x[i] -> rev[j*, i]` are
  rejected). Extra regular broadcast axes such as `k` may appear before or
  after `(parent_axes..., j*)` (for example `resp[k, i, j*]` or
  `resp[i, j*, k]`).
- **No extra internal axes or `internal_shape` on ragged producers**
  (`a[i] -> x[i, j*, k]` and `internal_shape=...` on a producer are rejected;
  `internal_shape` on ragged **consumers** is supported).
- **Consistent `*` marking**: element-wise indexing on a ragged axis must keep
  the `*` marker (`chunks[i, j*] -> emb[i, j*]`) or reduce it with `:`
  (`chunks[i, :] -> summary[i]`); omitting `*` (`chunks[i, j]`) raises
  `ValueError`.
- **No ragged outputs from non-`mapspec` functions**: a function without a
  `mapspec` cannot produce an array that is consumed with `j*` downstream;
  ragged outputs require a producer `mapspec` with at least one regular parent
  axis (for example `x[i] -> out[i, j*]`), or must be passed as a root pipeline
  input.
- **No column slicing across a ragged parent axis** (`y[:, j*]` is rejected,
  and `y[:, b, j*]` is rejected when the sliced axis is a parent axis; slicing
  a leading extra broadcast axis such as `resp[:, i, j*]` is supported).
- **No `fixed_indices` on a ragged axis, and no expanding `fixed_indices` on
  `resume=True`**: `fixed_indices={"j": 0}` is rejected. Fixing regular parent
  axes or extra broadcast axes (`fixed_indices={"i": 1, "k": 0}` or
  `fixed_indices={"i": slice(0, 2)}`) is supported, but `resume=True` refuses to
  expand `fixed_indices` on an already-persisted partial ragged output.
- **Adaptive integration**: {func}`~pipefunc.map.adaptive.create_learners` raises
  `NotImplementedError` on pipelines containing ragged `MapSpec`s.
- **Reusable sequence row types required**: ragged producer rows must be
  reusable sequences (`list`, `tuple`, or `np.ndarray`), not bare `str`,
  `bytes`, `bytearray`, `dict`, non-iterable scalars, or one-shot
  generators/iterators (which raise `TypeError` to prevent silently splitting
  strings, iterating dictionary keys, or exhausting generators).
