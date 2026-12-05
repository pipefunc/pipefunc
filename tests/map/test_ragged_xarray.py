"""Tests for xarray Dataset/DataArray and DataFrame export with ragged arrays."""

from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

from pipefunc import Pipeline, RaggedArray, pipefunc
from pipefunc.map import RunInfo, load_dataframe, load_xarray_dataset

if TYPE_CHECKING:
    from pathlib import Path

pytest.importorskip("xarray")
pytest.importorskip("pandas")

import pandas as pd

from pipefunc.map.xarray import (
    _dataset_to_dataframe,
    load_xarray,
    xarray_dataset_from_results,
    xarray_dataset_to_dataframe,
)

has_polars = importlib.util.find_spec("polars") is not None
_BACKENDS = ["pandas", *(["polars"] if has_polars else [])]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pipefunc(output_name="chunks", mapspec="doc[i] -> chunks[i, j*]")
def _split_doc(doc: str) -> list[str]:
    return doc.split()


@pipefunc(output_name="sums", mapspec="chunks[i, :] -> sums[i]")
def _sum_chunks(chunks: np.ndarray) -> int:
    return int(np.sum(chunks))


def _make_doc_pipeline() -> Pipeline:
    @pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")
    def embed_chunk(chunks: str) -> int:
        return len(chunks)

    @pipefunc(output_name="summary", mapspec="emb[i, :] -> summary[i]")
    def sum_emb(emb: np.ndarray) -> int:
        return int(np.sum(emb))

    return Pipeline([_split_doc, embed_chunk, sum_emb])


def _make_distinct_ab_funcs() -> tuple[Any, Any]:
    @pipefunc(output_name="a", mapspec="x[i] -> a[i, j*]")
    def prod_a(x: int) -> list[int]:
        return [x] * x

    @pipefunc(output_name="b", mapspec="x[i] -> b[i, j*]")
    def prod_b(x: int) -> list[int]:
        return [x] * (3 - x)

    return prod_a, prod_b


def _make_chunks_and_regular() -> tuple[Any, Any]:
    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def make_chunks(x: int) -> list[int]:
        return [x * 10] * x

    @pipefunc(output_name="regular", mapspec="v[i] -> regular[i]")
    def make_regular(v: int) -> int:
        return v * 2

    return make_chunks, make_regular


def _map_dict(pipeline: Pipeline, inputs: dict[str, Any], **kw: Any) -> Any:
    return pipeline.map(inputs, parallel=False, storage="dict", **kw)


def _map_disk(pipeline: Pipeline, inputs: dict[str, Any], run_folder: Path, **kw: Any) -> Any:
    return pipeline.map(inputs, run_folder=run_folder, parallel=False, storage="file_array", **kw)


def _col(df: Any, name: str) -> list[Any]:
    return df[name].tolist() if isinstance(df, pd.DataFrame) else df[name].to_list()


def _is_missing(val: Any) -> bool:
    return val is None or bool(pd.isna(val))


def _block_pyarrow(monkeypatch: pytest.MonkeyPatch) -> Any:
    import polars as pl

    def _no_pyarrow(*_args: Any, **_kwargs: Any) -> Any:
        msg = "pyarrow is required for from_pandas"
        raise ImportError(msg)

    monkeypatch.setattr(pl, "from_pandas", _no_pyarrow)
    return pl


# ===========================================================================
# 1. Core xarray Dataset/DataArray & DataFrame Export
# ===========================================================================


@pytest.mark.parametrize("backend", _BACKENDS)
def test_xarray_and_dataframe_no_cartesian_blowup(
    tmp_path: Path,
    backend: Literal["pandas", "polars"],
) -> None:
    pipeline = _make_doc_pipeline()
    docs = ["hello world", "a b c", "single"]  # lengths [2, 3, 1], total=6, N=3
    results = _map_disk(pipeline, {"doc": docs}, tmp_path)

    for ds in (results.to_xarray(), load_xarray_dataset(run_folder=tmp_path)):
        assert "i:j*" in ds.dims
        assert ds.sizes["i:j*"] == 6
        assert ds.sizes["i"] == 3
        assert {"doc:j", "doc"} <= set(ds.coords)
        assert ds["chunks"].dims == ("i:j*",)
        assert ds["emb"].dims == ("i:j*",)
        assert ds["summary"].dims == ("i",)

    da = load_xarray("emb", pipeline.mapspecs(), {"doc": docs}, run_folder=tmp_path)
    assert da.dims == ("i:j*",)
    assert da.to_numpy().tolist() == [5, 5, 1, 1, 1, 6]

    # DataFrame has exact total=6 rows (not total * N = 18)
    for df in (
        results.to_dataframe(backend=backend),
        load_dataframe(run_folder=tmp_path, backend=backend),
    ):
        assert len(df) == 6
        assert set(df.columns) == {"doc", "j", "chunks", "emb", "summary"}
        assert _col(df, "doc") == [
            "hello world",
            "hello world",
            "a b c",
            "a b c",
            "a b c",
            "single",
        ]
        assert _col(df, "j") == [0, 1, 0, 1, 2, 0]
        assert _col(df, "chunks") == ["hello", "world", "a", "b", "c", "single"]
        assert _col(df, "emb") == [5, 5, 1, 1, 1, 6]
        assert _col(df, "summary") == [10, 10, 3, 3, 3, 6]


def test_load_xarray_dataset_loads_run_info_and_store_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _map_disk(_make_doc_pipeline(), {"doc": ["hello world", "", "single"]}, tmp_path)
    counts = {"load": 0, "store": 0}
    orig_load, orig_init_store = RunInfo.load, RunInfo.init_store

    def _counting_load(cls: type[RunInfo], run_folder: str | Path) -> RunInfo:
        counts["load"] += 1
        return orig_load.__func__(cls, run_folder)  # type: ignore[attr-defined]

    def _counting_init_store(self: RunInfo) -> Any:
        counts["store"] += 1
        return orig_init_store(self)

    monkeypatch.setattr(RunInfo, "load", classmethod(_counting_load))
    monkeypatch.setattr(RunInfo, "init_store", _counting_init_store)

    ds = load_xarray_dataset(run_folder=tmp_path)
    assert set(ds.data_vars) == {"chunks", "emb", "summary"}
    assert counts == {"load": 1, "store": 1}


@pytest.mark.parametrize("backend", _BACKENDS)
def test_dataframe_mixed_empty_and_total_zero(
    tmp_path: Path,
    backend: Literal["pandas", "polars"],
) -> None:
    pipeline = _make_doc_pipeline()

    # Mixed empty + non-empty: total=3 + 1 empty parent = 4 rows
    r_mixed = _map_disk(pipeline, {"doc": ["a b", "", "c"]}, tmp_path / "mixed")
    df_mixed = r_mixed.to_dataframe(backend=backend)
    assert len(df_mixed) == 4
    assert _col(df_mixed, "doc") == ["a b", "a b", "", "c"]
    assert _col(df_mixed, "summary") == [2, 2, 0, 1]
    chunks_col = _col(df_mixed, "chunks")
    assert (chunks_col[0], chunks_col[1], chunks_col[3]) == ("a", "b", "c")
    assert _is_missing(chunks_col[2])
    assert _is_missing(_col(df_mixed, "j")[2])

    # All-empty (total == 0) WITH parent-level summary -> 2 parent rows preserved
    r_zero = _map_disk(pipeline, {"doc": ["", ""]}, tmp_path / "zero")
    df_zero_all = r_zero.to_dataframe(backend=backend)
    assert len(df_zero_all) == 2
    assert _col(df_zero_all, "summary") == [0, 0]
    assert all(_is_missing(v) for v in _col(df_zero_all, "chunks"))

    # All-empty (total == 0) ONLY ragged outputs -> 0 rows with expected columns
    df_zero_rag = load_dataframe("chunks", "emb", run_folder=tmp_path / "zero", backend=backend)
    assert len(df_zero_rag) == 0
    assert set(df_zero_rag.columns) == {"doc", "j", "chunks", "emb"}


def test_dataframe_duplicate_and_unhashable_parent_coords() -> None:
    # Duplicate parent values join by parent position, not Cartesian product
    df = _map_dict(_make_doc_pipeline(), {"doc": ["a b", "a b"]}).to_dataframe()
    assert len(df) == 4
    assert df["j"].tolist() == [0, 1, 0, 1]
    assert df["summary"].tolist() == [2, 2, 2, 2]

    # Unhashable parent values (lists) must not fail during MultiIndex or join
    expand = pipefunc(output_name="items", mapspec="xs[i] -> items[i, j*]")(
        lambda xs: [v * 10 for v in xs],
    )
    agg = pipefunc(output_name="total", mapspec="items[i, :] -> total[i]")(
        lambda items: int(np.sum(items)),
    )

    df_unhash = _map_dict(Pipeline([expand, agg]), {"xs": [[1, 2], [3]]}).to_dataframe()
    assert len(df_unhash) == 3
    assert df_unhash["items"].tolist() == [10, 20, 30]
    assert df_unhash["total"].tolist() == [30, 30, 30]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_xarray_dataframe_multi_parent_broadcast_internal_and_root_ragged(
    tmp_path: Path,
    backend: Literal["pandas", "polars"],
) -> None:
    # 1. Multi-parent: y[a, b, j*] + s[a, b]
    prod_2d = pipefunc(output_name="y", mapspec="a_in[a], b_in[b] -> y[a, b, j*]")(
        lambda a_in, b_in: [a_in * 10 + b_in + k for k in range(a_in + b_in)],
    )
    red_2d = pipefunc(output_name="s", mapspec="y[a, b, :] -> s[a, b]")(lambda y: int(np.sum(y)))

    r_mp = _map_dict(Pipeline([prod_2d, red_2d]), {"a_in": [1, 2], "b_in": [1, 2]})
    ds_mp = r_mp.to_xarray()
    assert "a:b:j*" in ds_mp.dims
    total_mp = r_mp["y"].output.total  # (1+1)+(1+2)+(2+1)+(2+2) = 12
    assert ds_mp.sizes["a:b:j*"] == total_mp
    assert len(r_mp.to_dataframe(backend=backend)) == total_mp

    # 2. Extra broadcast axis: resp[i, j*, k] + summary[i, k]
    apply = pipefunc(output_name="resp", mapspec="chunks[i, j*], prompt[k] -> resp[i, j*, k]")(
        lambda chunks, prompt: f"{prompt}:{chunks}",
    )
    red_bc = pipefunc(output_name="summary", mapspec="resp[i, :, k] -> summary[i, k]")(
        lambda resp: len(resp),
    )

    r_bc = _map_dict(
        Pipeline([_split_doc, apply, red_bc]),
        {"doc": ["a b", "c d e"], "prompt": ["P0", "P1"]},
    )
    assert r_bc.to_xarray()["resp"].dims == ("i:j*", "k")
    df_bc = r_bc.to_dataframe(backend=backend)
    assert len(df_bc) == 5 * 2
    assert set(df_bc.columns) == {"doc", "j", "prompt", "chunks", "resp", "summary"}

    # 3. Consumer internal_shape: vec[i, j*, d] + count[i]
    make_vec = pipefunc(
        output_name="vec",
        mapspec="chunks[i, j*] -> vec[i, j*, d]",
        internal_shape=(3,),
    )(lambda chunks: [len(chunks), 0, 1])
    count_chunks = pipefunc(output_name="count", mapspec="chunks[i, :] -> count[i]")(
        lambda chunks: len(chunks),
    )

    r_int = _map_dict(Pipeline([_split_doc, make_vec, count_chunks]), {"doc": ["hi there", "z"]})
    assert r_int.to_xarray()["vec"].dims == ("i:j*", "d")
    assert len(r_int.to_dataframe(backend=backend)) == 3 * 3

    # 4. Root ragged input -> consumer + reducer (from results AND run_folder)
    dbl = pipefunc(output_name="emb", mapspec="chunks[i, j*] -> emb[i, j*]")(
        lambda chunks: chunks * 2,
    )
    tot = pipefunc(output_name="total", mapspec="emb[i, :] -> total[i]")(
        lambda emb: int(np.sum(emb)),
    )

    p_root = Pipeline([dbl, tot])
    raw_inputs = {"chunks": [[1, 2], [3]]}
    r_root = _map_disk(p_root, raw_inputs, tmp_path / "root")
    ds_root = xarray_dataset_from_results(raw_inputs, r_root, p_root)
    assert "chunks" in ds_root.coords
    assert "i:j*" in ds_root.dims
    df_root = r_root.to_dataframe(backend=backend)
    assert len(df_root) == 3
    assert len(load_dataframe(run_folder=tmp_path / "root", backend=backend)) == 3
    assert set(df_root.columns) == {"i", "j", "chunks", "emb", "total"}


def test_xarray_dataframe_dynamic_upstream_and_two_ragged_dims() -> None:
    gen = pipefunc(output_name="x", mapspec="... -> x[i]")(lambda n: list(range(1, n + 1)))
    prod_a = pipefunc(output_name="a", mapspec="x[i] -> a[i, j*]")(lambda x: [x] * x)
    prod_b = pipefunc(output_name="b", mapspec="x[i] -> b[i, k*]")(lambda x: [x * 10])
    total_a = pipefunc(output_name="total_a")(lambda a: a.total)

    results = _map_dict(Pipeline([gen, prod_a, prod_b, total_a]), {"n": 3})
    ds = results.to_xarray()
    assert {"i:j*", "i:k*"} <= set(ds.dims)
    df = results.to_dataframe()
    assert "x_x" not in df.columns
    assert "x_y" not in df.columns
    assert len(df) == 6
    assert df["total_a"].tolist() == [6] * 6


def test_xarray_dataframe_mixed_coord_non_mapspec_ragged_and_root_join(tmp_path: Path) -> None:
    weight = pipefunc(
        output_name="weighted",
        mapspec="chunks[i, j*], weights[i, k] -> weighted[i, j*, k]",
    )(lambda chunks, weights: len(chunks) * weights)
    passthrough = pipefunc(output_name="raw_copy")(lambda chunks: chunks)

    pipeline = Pipeline([_split_doc, weight, passthrough])
    inputs = {"doc": ["hi there", "z"], "weights": np.array([[1.0, 2.0], [3.0, 4.0]])}
    run_folder = tmp_path / "mixed_coord"
    results = _map_disk(pipeline, inputs, run_folder)

    da = load_xarray("weighted", pipeline.mapspecs(), inputs, run_folder=run_folder)
    assert da.dims == ("i:j*", "k")
    assert "weights" in da.coords

    ds = results.to_xarray()
    assert ds["weighted"].dims == ("i:j*", "k")
    assert ds["raw_copy"].dims == ()

    df = results.to_dataframe()
    assert len(df) == 6
    assert isinstance(df["raw_copy"].iloc[0], RaggedArray)

    # Root ragged input joined with parent-level regular input `meta[i]`
    score = pipefunc(output_name="score", mapspec="chunks[i, j*], meta[i] -> score[i, j*]")(
        lambda chunks, meta: chunks + meta,
    )

    r_join = _map_dict(Pipeline([score]), {"chunks": [[1, 2], [], [3]], "meta": [10, 20, 30]})
    assert r_join["score"].output.to_list() == [[11, 12], [], [33]]
    df_join = r_join.to_dataframe()
    assert len(df_join) == 3
    assert df_join["score"].tolist() == [11, 12, 33]


def test_default_valued_root_ragged_array_xarray_and_dataframe_export(tmp_path: Path) -> None:
    """Default-valued root RaggedArrays export cleanly via to_xarray/to_dataframe/load_*."""
    default_chunks = RaggedArray.from_lists([[1, 2], [3]])

    @pipefunc(output_name="doubled", mapspec="chunks[i, j*] -> doubled[i, j*]")
    def double(chunks: int) -> int:
        return chunks * 2

    p1 = Pipeline([double])
    p1.update_defaults({"chunks": default_chunks})
    res1 = _map_disk(p1, {}, tmp_path / "run1")
    for ds1 in (res1.to_xarray(), load_xarray_dataset(run_folder=tmp_path / "run1")):
        assert "chunks" in ds1.coords
        assert "doubled" in ds1.data_vars
    for df1 in (
        res1.to_dataframe(backend="pandas"),
        load_dataframe(run_folder=tmp_path / "run1", backend="pandas"),
    ):
        assert df1["chunks"].tolist() == [1, 2, 3]
        assert df1["doubled"].tolist() == [2, 4, 6]

    # Reducer-only subpipeline with default root RaggedArray (no '*' in mapspec)
    p2 = Pipeline([_sum_chunks])
    p2.update_defaults({"chunks": default_chunks})
    res2 = _map_disk(p2, {}, tmp_path / "run2")
    for ds2 in (res2.to_xarray(), load_xarray_dataset(run_folder=tmp_path / "run2")):
        assert ds2["sums"].to_numpy().tolist() == [3, 3]
    assert res2.to_dataframe(backend="pandas")["sums"].tolist() == [3, 3]


def test_non_ragged_dataframe_no_coords_and_ragged_root_reducer() -> None:
    """Non-ragged coord-free datasets keep 1-row DataFrame while ragged-root reducers expand."""

    @pipefunc(output_name="x", mapspec="... -> x[i]", internal_shape=(3,))
    def make_vec() -> np.ndarray:
        return np.array([10, 20, 30])

    @pipefunc(output_name="y", mapspec="x[i] -> y[i]")
    def double_vec(x: int) -> int:
        return x * 2

    df_single = Pipeline([make_vec]).map({}, parallel=False).to_dataframe()
    assert len(df_single) == 1
    assert np.array_equal(df_single["x"].iloc[0], np.array([10, 20, 30]))

    df_leaf = (
        Pipeline([make_vec, double_vec])
        .map({}, parallel=False)
        .to_dataframe(load_intermediate=False)
    )
    assert len(df_leaf) == 1
    assert np.array_equal(df_leaf["y"].iloc[0], np.array([20, 40, 60]))

    # Ragged-root reducer with RaggedArray input still expands to N rows
    res_rag = Pipeline([_sum_chunks]).map(
        {"chunks": RaggedArray.from_lists([[1, 2], [], [3, 4, 5]])},
        parallel=False,
    )
    assert res_rag.to_xarray(load_intermediate=False).coords["i"].to_numpy().tolist() == [0, 1, 2]
    df_rag = res_rag.to_dataframe(load_intermediate=False)
    assert len(df_rag) == 3
    assert df_rag["sums"].tolist() == [3, 0, 12]


def test_xarray_isel_dataframe_alignment() -> None:
    """xarray_dataset_to_dataframe preserves exact parent alignment after ds.isel(...) slicing."""

    @pipefunc(output_name="summary", mapspec="chunks[i, :] -> summary[i]")
    def summarize(chunks: np.ndarray) -> str:
        return f"n={len(chunks)}:{'|'.join(chunks)}"

    ds = (
        Pipeline([_split_doc, summarize])
        .map({"doc": ["alpha", "beta gamma"]}, parallel=False)
        .to_xarray()
    )

    def _to_clean_df(indexers: dict[str, Any]) -> pd.DataFrame:
        df = xarray_dataset_to_dataframe(ds.isel(indexers))
        assert not any(c.startswith("__pipefunc_pos_") for c in df.columns)
        return df

    df_rev = _to_clean_df({"i:j*": [1, 0]})
    by_tok = dict(zip(df_rev["chunks"], zip(df_rev["doc"], df_rev["summary"], df_rev["j"])))
    assert by_tok["alpha"] == ("alpha", "n=1:alpha", 0)
    assert by_tok["beta"] == ("beta gamma", "n=2:beta|gamma", 0)

    df_short = _to_clean_df({"i:j*": [0]})
    row_alpha = df_short[df_short["chunks"] == "alpha"].iloc[0]
    assert (row_alpha["doc"], row_alpha["summary"], row_alpha["j"]) == ("alpha", "n=1:alpha", 0)

    for _, row in _to_clean_df({"i": [1, 0]}).iterrows():
        exp = (
            ("alpha", "n=1:alpha") if row["chunks"] == "alpha" else ("beta gamma", "n=2:beta|gamma")
        )
        assert (row["doc"], row["summary"]) == exp

    df_scalar_r = _to_clean_df({"i:j*": 0})
    assert len(df_scalar_r) == 2
    row0 = df_scalar_r[df_scalar_r["doc"] == "alpha"].iloc[0]
    row1 = df_scalar_r[df_scalar_r["doc"] == "beta gamma"].iloc[0]
    assert (row0["chunks"], row0["j"], row0["summary"]) == ("alpha", 0, "n=1:alpha")
    assert _is_missing(row1["chunks"])
    assert _is_missing(row1["j"])
    assert row1["summary"] == "n=2:beta|gamma"


@pytest.mark.parametrize("backend", _BACKENDS)
def test_xarray_scalar_isel_preserves_parent_alignment(
    backend: Literal["pandas", "polars"],
) -> None:
    """Scalar isel on ragged or parent dims preserves alignment and genuine single_outputs."""

    @pipefunc(output_name="summary", mapspec="chunks[i, :] -> summary[i]")
    def summarize(chunks: np.ndarray) -> str:
        return f"n={len(chunks)}:{'|'.join(chunks)}"

    @pipefunc(output_name="total_tokens")
    def count_tokens(chunks: RaggedArray) -> int:
        return chunks.total

    ds = (
        Pipeline([_split_doc, summarize, count_tokens])
        .map({"doc": ["alpha", "beta gamma"]}, parallel=False)
        .to_xarray()
    )

    # 1. Scalar isel on ragged dim alone (no other data_vars) -> exact single row, no 0-d error
    df_alone = _dataset_to_dataframe(ds[["chunks"]].isel({"i:j*": 0}), backend=backend)
    assert len(df_alone) == 1
    assert _col(df_alone, "doc") == ["alpha"]
    assert _col(df_alone, "j") == [0]
    assert _col(df_alone, "chunks") == ["alpha"]

    # 2. Scalar isel on ragged dim with parent-level summary + genuine single_output
    df_r0 = _dataset_to_dataframe(ds.isel({"i:j*": 0}), backend=backend)
    assert len(df_r0) == 2
    by_doc = dict(
        zip(
            _col(df_r0, "doc"),
            zip(
                _col(df_r0, "chunks"),
                _col(df_r0, "j"),
                _col(df_r0, "summary"),
                _col(df_r0, "total_tokens"),
            ),
        ),
    )
    assert by_doc["alpha"] == ("alpha", 0, "n=1:alpha", 3)
    assert _is_missing(by_doc["beta gamma"][0])
    assert _is_missing(by_doc["beta gamma"][1])
    assert by_doc["beta gamma"][2:] == ("n=2:beta|gamma", 3)

    # 3. Scalar isel on parent dim: summary matches only i=0 while single_output broadcasts to all rows
    df_i0 = _dataset_to_dataframe(ds.isel({"i": 0}), backend=backend)
    assert len(df_i0) == 3
    assert _col(df_i0, "total_tokens") == [3, 3, 3]
    rows_i0 = list(
        zip(_col(df_i0, "doc"), _col(df_i0, "j"), _col(df_i0, "chunks"), _col(df_i0, "summary")),
    )
    alpha_rows = [r for r in rows_i0 if r[0] == "alpha"]
    beta_rows = [r for r in rows_i0 if r[0] == "beta gamma"]
    assert alpha_rows == [("alpha", 0, "alpha", "n=1:alpha")]
    assert [(r[1], r[2]) for r in beta_rows] == [(0, "beta"), (1, "gamma")]
    assert all(_is_missing(r[3]) for r in beta_rows)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_xarray_scalar_isel_after_rename(
    tmp_path: Path,
    backend: Literal["pandas", "polars"],
) -> None:
    """Renaming ragged variables before scalar isel preserves parent alignment and NaNs."""

    @pipefunc(output_name="rows", mapspec="x[i] -> rows[i, j*]")
    def make_rows(x: int) -> list[int]:
        return [10, 20] if x == 0 else [30]

    @pipefunc(output_name="summary", mapspec="rows[i, :] -> summary[i]")
    def summarize(rows: np.ndarray) -> int:
        return int(np.sum(rows))

    @pipefunc(output_name="total")
    def count_total(rows: RaggedArray) -> int:
        return rows.total

    pipeline = Pipeline([make_rows, summarize, count_total])
    results = _map_disk(pipeline, {"x": [0, 1]}, tmp_path)
    ds = results.to_xarray()
    assert "_pipefunc_orig_dims" not in ds.attrs

    # 1. ds.rename({"rows": "values"}).isel({"i:j*": 0}) aligns values with parent 0 only
    df_r0 = _dataset_to_dataframe(
        ds.rename({"rows": "values"}).isel({"i:j*": 0}),
        backend=backend,
    )
    assert len(df_r0) == 2
    by_x = dict(
        zip(
            _col(df_r0, "x"),
            zip(
                _col(df_r0, "values"),
                _col(df_r0, "j"),
                _col(df_r0, "summary"),
                _col(df_r0, "total"),
            ),
        ),
    )
    assert by_x[0] == (10, 0, 30, 3)
    assert _is_missing(by_x[1][0])
    assert _is_missing(by_x[1][1])
    assert by_x[1][2:] == (30, 3)

    # 2. ds.rename({"rows": "values"}).isel(i=0) aligns summary with parent 0 only
    df_i0 = _dataset_to_dataframe(
        ds.rename({"rows": "values"}).isel(i=0),
        backend=backend,
    )
    assert len(df_i0) == 3
    assert _col(df_i0, "total") == [3, 3, 3]
    rows_i0 = list(
        zip(
            _col(df_i0, "x"),
            _col(df_i0, "j"),
            _col(df_i0, "values"),
            _col(df_i0, "summary"),
        ),
    )
    x0_rows = [r for r in rows_i0 if r[0] == 0]
    x1_rows = [r for r in rows_i0 if r[0] == 1]
    assert x0_rows == [(0, 0, 10, 30), (0, 1, 20, 30)]
    assert len(x1_rows) == 1
    assert x1_rows[0][:3] == (1, 0, 30)
    assert _is_missing(x1_rows[0][3])

    # 3. DataArray.rename("values").to_dataset().isel({"i:j*": 0}) preserves alignment cleanly
    for da in (
        ds["rows"],
        load_xarray("rows", pipeline.mapspecs(), {"x": [0, 1]}, run_folder=tmp_path),
    ):
        df_da = _dataset_to_dataframe(
            da.rename("values").to_dataset().isel({"i:j*": 0}),
            backend=backend,
        )
        assert len(df_da) == 1
        assert not any(c.startswith("__pipefunc_pos_") for c in df_da.columns)
        assert _col(df_da, "x") == [0]
        assert _col(df_da, "j") == [0]
        assert _col(df_da, "values") == [10]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_xarray_rename_ragged_dim_preserves_parent_alignment(
    backend: Literal["pandas", "polars"],
) -> None:
    """Renaming a ragged dimension (e.g. i:j* -> obs) preserves parent alignment without Cartesian product."""

    @pipefunc(output_name="rows", mapspec="x[i] -> rows[i, j*]")
    def make_rows(x: int) -> list[int]:
        return [10, 20] if x == 0 else [30]

    @pipefunc(output_name="summary", mapspec="rows[i, :] -> summary[i]")
    def count_rows(rows: np.ndarray) -> int:
        return len(rows)

    pipeline = Pipeline([make_rows, count_rows])
    ds = _map_dict(pipeline, {"x": [0, 1]}).to_xarray()
    ds_renamed = ds.rename({"i:j*": "obs"})
    assert "obs" in ds_renamed.dims
    assert "i:j*" not in ds_renamed.dims

    frames = [_dataset_to_dataframe(ds_renamed, backend=backend)]
    if backend == "pandas":
        frames.append(xarray_dataset_to_dataframe(ds_renamed))

    for df in frames:
        assert len(df) == 3
        assert not any(c.startswith("__pipefunc_pos_") for c in df.columns)
        assert "obs" not in df.columns
        assert list(
            zip(_col(df, "x"), _col(df, "j"), _col(df, "rows"), _col(df, "summary")),
        ) == [(0, 0, 10, 2), (0, 1, 20, 2), (1, 0, 30, 1)]

    # Slicing along the renamed ragged dimension also keeps exact parent alignment
    df_sliced = _dataset_to_dataframe(ds_renamed.isel(obs=[0, 2]), backend=backend)
    assert len(df_sliced) == 2
    assert not any(c.startswith("__pipefunc_pos_") for c in df_sliced.columns)
    assert list(
        zip(
            _col(df_sliced, "x"),
            _col(df_sliced, "j"),
            _col(df_sliced, "rows"),
            _col(df_sliced, "summary"),
        ),
    ) == [(0, 0, 10, 2), (1, 0, 30, 1)]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_leading_slice_ragged_xarray_and_dataframe(
    backend: Literal["pandas", "polars"],
) -> None:
    """resp[:, i, j*] -> out[i, j*] exports cleanly to xarray and pandas/polars DataFrames."""
    make_a = pipefunc(output_name="a", mapspec="x[i] -> a[i, j*]")(lambda x: list(range(1, x + 1)))
    broadcast = pipefunc(output_name="resp", mapspec="p[k], a[i, j*] -> resp[k, i, j*]")(
        lambda p, a: p * 10 + a,
    )
    combine = pipefunc(output_name="out", mapspec="resp[:, i, j*] -> out[i, j*]")(
        lambda resp: int(np.sum(resp)),
    )

    full = Pipeline([make_a, broadcast, combine])
    full_res = full.map({"x": [2, 0, 1], "p": [1, 2, 3]}, parallel=False)

    sub = full.subpipeline(inputs={"resp"}, output_names={"out"})
    sub_res = sub.map({"resp": full_res["resp"].output}, parallel=False)
    ds = sub_res.to_xarray()
    assert ds["out"].dims == ("i:j*",)
    assert ds["out"].to_numpy().tolist() == [63, 66, 63]

    df = sub_res.to_dataframe(backend=backend)
    assert len(df) == 3
    assert _col(df, "i") == [0, 0, 2]
    assert _col(df, "j") == [0, 1, 0]
    assert _col(df, "out") == [63, 66, 63]


# ===========================================================================
# 2. Distinct CSR Layouts & Independent Same-Named Axes
# ===========================================================================


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    ("x_vals", "expected_sizes", "expected_a", "expected_b", "expected_rows"),
    [
        ([1], (1, 2), [1], [1, 1], [(1, 0, 1, 0, 1), (1, 0, 1, 1, 1)]),
        (
            [1, 2],
            (3, 3),
            [1, 2, 2],
            [1, 1, 2],
            [(1, 0, 1, 0, 1), (1, 0, 1, 1, 1), (2, 0, 2, 0, 2), (2, 1, 2, 0, 2)],
        ),
    ],
)
def test_distinct_csr_layouts_same_axis_spelling(
    tmp_path: Path,
    backend: Literal["pandas", "polars"],
    x_vals: list[int],
    expected_sizes: tuple[int, int],
    expected_a: list[int],
    expected_b: list[int],
    expected_rows: list[tuple[int, ...]],
) -> None:
    pipeline = Pipeline(list(_make_distinct_ab_funcs()))
    res = _map_disk(pipeline, {"x": x_vals}, tmp_path)

    for ds in (res.to_xarray(), load_xarray_dataset(run_folder=tmp_path)):
        assert ds["a"].dims == ("i:j*",)
        assert ds["b"].dims == ("i:j*#2",)
        assert (ds.sizes["i:j*"], ds.sizes["i:j*#2"]) == expected_sizes
        assert {"x:j", "x:j#2"} <= set(ds.coords)
        assert ds["a"].to_numpy().tolist() == expected_a
        assert ds["b"].to_numpy().tolist() == expected_b

    for df in (
        res.to_dataframe(backend=backend),
        load_dataframe(run_folder=tmp_path, backend=backend),
    ):
        rows = sorted(zip(*(_col(df, k) for k in ("x", "j", "a", "j#2", "b"))))
        assert rows == expected_rows
        assert all(x == a == b for x, _, a, _, b in rows)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_distinct_csr_layouts_empty_parent_and_consumers(backend: str) -> None:
    prod_a, prod_b = _make_distinct_ab_funcs()

    # Empty row on parent 0 for `a`, 3 rows for `b` -> outer join yields 5 rows
    df3 = _map_dict(Pipeline([prod_a, prod_b]), {"x": [0, 2]}).to_dataframe(backend=backend)
    assert len(df3) == 5
    triples = list(zip(_col(df3, "x"), _col(df3, "a"), _col(df3, "b")))
    p0 = [(a, b) for x, a, b in triples if x == 0]
    p1 = [(a, b) for x, a, b in triples if x == 2]
    assert len(p0) == 3
    assert all(_is_missing(a) and b == 0 for a, b in p0)
    assert p1 == [(2.0, 2), (2.0, 2)]

    # Downstream consumers on distinct layouts share only their own ragged domain
    inc_a = pipefunc(output_name="a2", mapspec="a[i, j*] -> a2[i, j*]")(lambda a: a + 10)
    inc_b = pipefunc(output_name="b2", mapspec="b[i, j*] -> b2[i, j*]")(lambda b: b + 100)

    res_c = _map_dict(Pipeline([prod_a, inc_a, prod_b, inc_b]), {"x": [1, 2]})
    ds_c = res_c.to_xarray()
    assert ds_c["a"].dims == ds_c["a2"].dims == ("i:j*",)
    assert ds_c["b"].dims == ds_c["b2"].dims == ("i:j*#2",)
    df_c = res_c.to_dataframe(backend=backend)
    assert sorted(zip(*(_col(df_c, k) for k in ("x", "a", "a2", "b", "b2")))) == [
        (1, 1, 11, 1, 101),
        (1, 1, 11, 1, 101),
        (2, 2, 12, 2, 102),
        (2, 2, 12, 2, 102),
    ]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_dataframe_independent_same_named_axis_different_extents(backend: str) -> None:
    """Independent branches reusing axis 'i' with different extents cross-join without error."""
    make_chunks, make_regular = _make_chunks_and_regular()

    df1 = _map_dict(Pipeline([make_chunks, make_regular]), {"x": [1], "v": [5, 6]}).to_dataframe(
        backend=backend,
    )
    assert len(df1) == 2
    assert _col(df1, "x") == [1, 1]
    assert _col(df1, "chunks") == [10, 10]
    assert _col(df1, "j") == [0, 0]
    assert sorted(zip(_col(df1, "v"), _col(df1, "regular"))) == [(5, 10), (6, 12)]

    # Both branches ragged with same axis label 'i' and different parent extents
    @pipefunc(output_name="other", mapspec="v[i] -> other[i, j*]")
    def make_other(v: int) -> list[int]:
        return [v, v + 1]

    df2 = _map_dict(Pipeline([make_chunks, make_other]), {"x": [1], "v": [5, 6]}).to_dataframe(
        backend=backend,
    )
    assert len(df2) == 4
    assert _col(df2, "x") == [1, 1, 1, 1]
    assert _col(df2, "chunks") == [10, 10, 10, 10]
    assert sorted(zip(_col(df2, "v"), _col(df2, "other"))) == [(5, 5), (5, 6), (6, 6), (6, 7)]


def test_dataframe_same_named_axis_same_extent_preserves_outer_join() -> None:
    """Same axis label with matching extent outer-joins cleanly and preserves empty rows."""
    df = _map_dict(
        Pipeline(list(_make_chunks_and_regular())),
        {"x": [0, 2], "v": [5, 6]},
    ).to_dataframe(
        backend="pandas",
    )
    assert len(df) == 3
    row_i0 = df[df["v"] == 5]
    assert len(row_i0) == 1
    assert (row_i0["x"].iloc[0], row_i0["regular"].iloc[0]) == (0, 10)
    assert pd.isna(row_i0["chunks"].iloc[0])

    rows_i1 = df[df["v"] == 6]
    assert rows_i1["x"].tolist() == [2, 2]
    assert rows_i1["chunks"].tolist() == [20, 20]
    assert rows_i1["regular"].tolist() == [12, 12]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_dataframe_fallback_synthetic_coords_colliding_labels_different_sizes(
    backend: str,
) -> None:
    """Two independent root RaggedArrays with colliding fallback label 'i' and different sizes."""

    double_a = pipefunc(output_name="a_out", mapspec="a[i, j*] -> a_out[i, j*]")(lambda a: a * 2)
    double_b = pipefunc(output_name="b_out", mapspec="b[i, k*] -> b_out[i, k*]")(lambda b: b * 3)

    df = _map_dict(
        Pipeline([double_a, double_b]),
        {"a": RaggedArray.from_lists([[1]]), "b": RaggedArray.from_lists([[10], [20, 30]])},
    ).to_dataframe(backend=backend)
    assert len(df) == 3
    assert {"i", "i_idx"} <= set(df.columns)
    assert _col(df, "a_out") == [2, 2, 2]
    assert sorted(_col(df, "b_out")) == [30, 60, 90]


# ===========================================================================
# 3. Special Column Names, NaN/Fractional Coords & Polars Without PyArrow
# ===========================================================================


@pytest.mark.parametrize("backend", _BACKENDS)
def test_output_named_j_and_collision_with_j_idx(backend: str) -> None:
    make_j = pipefunc(output_name="j", mapspec="x[i] -> j[i, j*]")(
        lambda x: [x * 10 + k for k in range(x)],
    )
    count_j = pipefunc(output_name="count", mapspec="j[i, :] -> count[i]")(lambda j: len(j))

    res = _map_dict(Pipeline([make_j, count_j]), {"x": [1, 2]})
    assert res.to_xarray()["j"].to_numpy().tolist() == [10, 20, 21]

    df = res.to_dataframe(backend=backend)
    assert {"j", "j_idx"} <= set(df.columns)
    assert _col(df, "j") == [10, 20, 21]
    assert _col(df, "j_idx") == [0, 0, 1]
    assert _col(df, "x") == [1, 2, 2]
    assert _col(df, "count") == [1, 2, 2]

    # When BOTH `j` and `j_idx` are real outputs, ragged level gets `j_idx_2`
    make_j_idx = pipefunc(output_name="j_idx", mapspec="j[i, j*] -> j_idx[i, j*]")(
        lambda j: j + 100,
    )

    df2 = _map_dict(Pipeline([make_j, make_j_idx]), {"x": [1, 2]}).to_dataframe(backend=backend)
    assert {"x", "j", "j_idx", "j_idx_2"} <= set(df2.columns)
    assert _col(df2, "j") == [10, 20, 21]
    assert _col(df2, "j_idx") == [110, 120, 121]
    assert _col(df2, "j_idx_2") == [0, 0, 1]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_output_named_internal_pos_prefix_survives(backend: str) -> None:
    make_rows = pipefunc(output_name="rows", mapspec="x[i] -> rows[i, j*]")(
        lambda x: [x * 10 + k for k in range(x)],
    )
    make_pos_i = pipefunc(output_name="__pipefunc_pos__i", mapspec="x[i] -> __pipefunc_pos__i[i]")(
        lambda x: x * 100,
    )
    make_pf_pos_i = pipefunc(
        output_name="__pf_pos_i__",
        mapspec="rows[i, j*] -> __pf_pos_i__[i, j*]",
    )(lambda rows: rows + 1)

    df = _map_dict(Pipeline([make_rows, make_pos_i, make_pf_pos_i]), {"x": [0, 2]}).to_dataframe(
        backend=backend,
    )
    assert {"__pipefunc_pos__i", "__pf_pos_i__"} <= set(df.columns)
    assert _col(df, "x") == [0, 2, 2]
    assert _col(df, "__pipefunc_pos__i") == [0, 200, 200]
    pf_vals = _col(df, "__pf_pos_i__")
    assert _is_missing(pf_vals[0])
    assert pf_vals[1:] == [21.0, 22.0]


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    ("mode", "expected_rows"),
    [
        ("nan_empty", [(1.75, 1, 10.0), (float("nan"), 0, float("nan"))]),
        (
            "first_empty",
            [(1.75, 0, float("nan")), (float("nan"), 2, 20.0), (float("nan"), 2, 30.0)],
        ),
        ("both_nonempty", [(1.75, 1, 10.0), (float("nan"), 2, 20.0), (float("nan"), 2, 30.0)]),
    ],
)
def test_fractional_and_nan_parent_coords_preserved(
    backend: str,
    mode: str,
    expected_rows: list[tuple[float, int, float]],
) -> None:
    @pipefunc(output_name="rows", mapspec="x[x] -> rows[x, j*]")
    def make_rows(x: float) -> list[int]:
        if mode == "nan_empty":
            return [] if np.isnan(x) else [10]
        if mode == "first_empty":
            return [20, 30] if np.isnan(x) else []
        return [20, 30] if np.isnan(x) else [10]

    @pipefunc(output_name="count", mapspec="rows[x, :] -> count[x]")
    def count_rows(rows: np.ndarray) -> int:
        return len(rows)

    df = _map_dict(Pipeline([make_rows, count_rows]), {"x": [1.75, float("nan")]}).to_dataframe(
        backend=backend,
    )
    assert len(df) == len(expected_rows)
    if backend == "pandas":
        assert pd.api.types.is_float_dtype(df["x"].dtype)
    else:
        import polars as pl

        assert df["x"].dtype == pl.Float64

    for (ax, ac, ar), (ex, ec, er) in zip(
        zip(_col(df, "x"), _col(df, "count"), _col(df, "rows")),
        expected_rows,
    ):
        assert _is_missing(ax) if np.isnan(ex) else ax == ex
        assert ac == ec
        assert _is_missing(ar) if np.isnan(er) else ar == er

    if mode == "nan_empty":
        # String ragged values also exercise Polars fallback when PyArrow is absent
        make_tags = pipefunc(output_name="tags", mapspec="x[x] -> tags[x, j*]")(
            lambda x: [] if np.isnan(x) else ["ok"],
        )
        count_tags = pipefunc(output_name="n_tags", mapspec="tags[x, :] -> n_tags[x]")(
            lambda tags: len(tags),
        )
        df_str = _map_dict(
            Pipeline([make_tags, count_tags]),
            {"x": [1.75, float("nan")]},
        ).to_dataframe(
            backend=backend,
        )
        xs, tags_out = _col(df_str, "x"), _col(df_str, "tags")
        assert (xs[0], tags_out[0], _is_missing(xs[1]), _is_missing(tags_out[1])) == (
            1.75,
            "ok",
            True,
            True,
        )


@pytest.mark.skipif(not has_polars, reason="polars not installed")
def test_polars_without_pyarrow_preserves_dict_objects(monkeypatch: pytest.MonkeyPatch) -> None:
    pl = _block_pyarrow(monkeypatch)

    make_dict = pipefunc(output_name="d", mapspec="x[i] -> d[i]")(
        lambda x: {"a": 1} if x == 0 else {"b": 2},
    )
    df_reg = _map_dict(Pipeline([make_dict]), {"x": [0, 1]}).to_dataframe(backend="polars")
    assert (df_reg["d"].dtype, df_reg["d"].to_list()) == (pl.Object, [{"a": 1}, {"b": 2}])

    make_ragged_dicts = pipefunc(output_name="rows", mapspec="x[i] -> rows[i, j*]")(
        lambda x: [{"a": 1}] if x == 0 else ([] if x == 1 else [{"b": 2}]),
    )
    count_rows = pipefunc(output_name="cnt", mapspec="rows[i, :] -> cnt[i]")(lambda rows: len(rows))

    df_rag = _map_dict(Pipeline([make_ragged_dicts, count_rows]), {"x": [0, 1, 2]}).to_dataframe(
        backend="polars",
    )
    assert df_rag["rows"].dtype == pl.Object
    assert df_rag["rows"].to_list() == [{"a": 1}, None, {"b": 2}]
    assert df_rag["cnt"].to_list() == [1, 0, 1]


@pytest.mark.skipif(not has_polars, reason="polars not installed")
def test_polars_without_pyarrow_cross_and_outer_joins(monkeypatch: pytest.MonkeyPatch) -> None:
    """Polars export falls back cleanly when pyarrow is unavailable."""
    pl = _block_pyarrow(monkeypatch)
    pipeline = Pipeline(list(_make_chunks_and_regular()))

    pl_diff = _map_dict(pipeline, {"x": [1], "v": [5, 6]}).to_dataframe(backend="polars")
    assert len(pl_diff) == 2
    assert pl_diff["chunks"].to_list() == [10, 10]

    pl_same = _map_dict(pipeline, {"x": [0, 2], "v": [5, 6]}).to_dataframe(backend="polars")
    assert len(pl_same) == 3
    assert pl_same.filter(pl.col("v") == 5)["chunks"].to_list() == [None]
    assert pl_same.filter(pl.col("v") == 6)["chunks"].to_list() == [20, 20]


def test_xarray_domain_registry_and_missing_or_non_mapspec_ragged_deps() -> None:
    """Domain coord collision loop, load_intermediate=False, and non-mapspec RaggedArray dep."""
    import xarray as xr

    from pipefunc.map.xarray import (
        _RAGGED_DOMAINS_ATTR,
        _RaggedDomain,
        _RaggedDomainRegistry,
    )

    # 1. _RaggedDomainRegistry.register_coord collision + while loop
    reg = _RaggedDomainRegistry()
    d1 = _RaggedDomain("i_j", ("i",), "j", (2,), (np.array([0, 1]),), np.array([0, 0]))
    d2 = _RaggedDomain("i_j#2", ("i",), "j", (2,), (np.array([0, 1]),), np.array([0, 0]))
    assert reg.register_coord(d1, "x#2", "j") == "x#2"
    assert reg.register_coord(d1, "x", "j") == "x"
    assert reg.register_coord(d2, "x", "j") == "x#3"

    # 2. _xarray_ragged skips intermediate regular dependency when load_intermediate=False
    @pipefunc(output_name="y", internal_shape=(2,))
    def make_y() -> list[int]:
        return [10, 20]

    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def make_c(x: int) -> list[int]:
        return [x]

    @pipefunc(output_name="out", mapspec="chunks[i, j*], y[i] -> out[i, j*]")
    def add_y(chunks: int, y: int) -> int:
        return chunks + y

    res_inter = _map_dict(Pipeline([make_y, make_c, add_y]), {"x": [1, 2]})
    ds_no_inter = res_inter.to_xarray(load_intermediate=False)
    assert "out" in ds_no_inter.data_vars

    # 3. _xarray handles non-mapspec intermediate returning a RaggedArray
    @pipefunc(output_name="ra")
    def make_ra(n: int) -> RaggedArray:
        return RaggedArray.from_lists([[1, 2], [3]][:n])

    @pipefunc(output_name="lens", mapspec="ra[i] -> lens[i]")
    def row_len(ra: np.ndarray) -> int:
        return len(ra)

    res_ra = _map_dict(Pipeline([make_ra, row_len]), {"n": 2})
    ds_ra = res_ra.to_xarray(load_intermediate=True)
    assert ds_ra["lens"].to_numpy().tolist() == [2, 1]

    # 4. _get_ragged_domains ignores non-_RaggedDomain attr entries
    plain_ds = xr.Dataset({"v": ("i", [1, 2])}, coords={"i": [0, 1]})
    plain_ds.attrs[_RAGGED_DOMAINS_ATTR] = {"bad": "not_a_domain"}
    df_plain = xarray_dataset_to_dataframe(plain_ds)
    assert df_plain["v"].tolist() == [1, 2]


def test_xarray_to_dataframe_dropped_pos_coords_tuple_coords_and_var_collision() -> None:
    """Fallback pos coords, extra-dim tuple coords, parent-coord/var collision, and scalar paths."""
    import xarray as xr

    from pipefunc.map.xarray import _POS_COORD_PREFIX, _RAGGED_ORIG_DIMS_ATTR

    # 1. Extra-dim tuple coord ("a:b") on ragged consumer + regular output
    @pipefunc(output_name="chunks", mapspec="x[i] -> chunks[i, j*]")
    def make_chunks(x: int) -> list[int]:
        return [x] * x

    @pipefunc(output_name="reg", mapspec="x[i] -> reg[i]")
    def double_x(x: int) -> int:
        return x * 2

    @pipefunc(output_name="out", mapspec="chunks[i, j*], a[k], b[k] -> out[i, j*, k]")
    def combine(chunks: int, a: int, b: int) -> int:
        return chunks + a + b

    @pipefunc(output_name="scalar")
    def make_scalar() -> int:
        return 7

    pipe = Pipeline([make_chunks, double_x, combine, make_scalar])
    ds = _map_dict(pipe, {"x": [1, 2], "a": [10, 20], "b": [100, 200]}).to_xarray()
    df = xarray_dataset_to_dataframe(ds)
    assert {"a", "b", "out", "reg", "scalar"} <= set(df.columns)

    # 2. Dropped __pipefunc_pos__* coords hit regular & ragged fallback branches
    pos_coords = [c for c in ds.coords if str(c).startswith(_POS_COORD_PREFIX)]
    ds_no_pos = ds.drop_vars(pos_coords)
    df_no_pos = xarray_dataset_to_dataframe(ds_no_pos)
    assert len(df_no_pos) == len(df)

    # Also test ragged dim length mismatch when pos coord is missing (non-resolvable ragged dim)
    ds_no_pos_sliced = ds_no_pos.isel({"i:j*": [0]})
    df_no_pos_sliced = xarray_dataset_to_dataframe(ds_no_pos_sliced)
    assert len(df_no_pos_sliced) >= 1

    # 3. Data var colliding with parent coord name on different dims -> '_coord' suffix
    ds_rag_only = ds[["out"]].assign(x=("k", [5, 6]))
    df_coll = xarray_dataset_to_dataframe(ds_rag_only)
    assert "x_coord" in df_coll.columns
    assert "x" in df_coll.columns

    # 4. _ragged_dataset_to_dataframe with scalar-only data vars (groups == [])
    rag_pos = [
        c for c in ds.coords if str(c).startswith(_POS_COORD_PREFIX) and "i:j*" in ds.coords[c].dims
    ]
    ds_scalar_with_domain = xr.Dataset(
        {"scalar": ds["scalar"]},
        coords={c: ds.coords[c] for c in rag_pos},
        attrs=dict(ds.attrs),
    )
    df_sc = xarray_dataset_to_dataframe(ds_scalar_with_domain)
    assert df_sc.to_dict(orient="list") == {"scalar": [7]}

    # 5. Non-ragged path drops residual __pipefunc_pos__* and handles 0-D ds with scalar coords
    ds_0d_with_coords = ds[["reg"]].isel(i=0)
    df_0d = xarray_dataset_to_dataframe(ds_0d_with_coords)
    assert df_0d["reg"].tolist() == [2]
    assert df_0d["x"].tolist() == [1]

    # 6. Missing _RAGGED_ORIG_DIMS_ATTR fallback during collapsed-dim restoration
    ds_no_orig = ds.copy(deep=True)
    ds_no_orig["reg"].attrs.pop(_RAGGED_ORIG_DIMS_ATTR, None)
    df_collapsed = xarray_dataset_to_dataframe(ds_no_orig.isel(i=0))
    assert len(df_collapsed) >= 1


def test_xarray_to_dataframe_parent_remap_partial_empty_and_scalar_coord() -> None:
    """Exercise _remap_parent_indices (mixed/empty/partial) and _apply_parent_coords edge cases."""

    # 1. 2-D parent ragged + 2-D regular coords (numeric & object) sliced along one parent axis
    @pipefunc(output_name="chunks", mapspec="a[i], b[k] -> chunks[i, k, j*]")
    def make_grid_chunks(a: int, b: str) -> list[int]:
        return [a] if (a == 10 and b == "u") or (a == 20 and b == "v") else []

    @pipefunc(output_name="grid", mapspec="mat[i, k] -> grid[i, k]")
    def use_grid(mat: int) -> int:
        return mat * 2

    pipe_num = Pipeline([make_grid_chunks, use_grid])
    ds = _map_dict(
        pipe_num,
        {"a": [10, 20], "b": ["u", "v"], "mat": np.array([[1, 2], [3, 4]])},
    ).to_xarray()
    # Add a 0-D scalar user coord (hits `not axis_keys`)
    ds = ds.assign_coords(tag=42)

    # Slice i=[1] while ragged dim still contains i=0 and i=1 -> partial remap (numeric)
    df_partial = xarray_dataset_to_dataframe(ds.isel(i=[1]))
    assert len(df_partial) >= 2
    assert df_partial["mat"].isna().any()

    # Same partial remap with object-dtype 2-D coord
    @pipefunc(output_name="grid_s", mapspec="lbl[i, k] -> grid_s[i, k]")
    def use_lbl(lbl: str) -> int:
        return len(lbl)

    ds_obj = _map_dict(
        Pipeline([make_grid_chunks, use_lbl]),
        {
            "a": [10, 20],
            "b": ["u", "v"],
            "lbl": np.array([["aa", "bb"], ["cc", "dd"]], dtype=object),
        },
    ).to_xarray()
    df_obj_partial = xarray_dataset_to_dataframe(ds_obj.isel(i=[1]))
    assert df_obj_partial["lbl"].isna().any()

    # Ragged entries only at i=0, sliced to i=[1] with grid dropped -> all out-of-slice remap
    ds_only_i0 = _map_dict(
        pipe_num,
        {"a": [10, 30], "b": ["u", "v"], "mat": np.array([[1, 2], [3, 4]])},
    ).to_xarray()
    df_oob = xarray_dataset_to_dataframe(ds_only_i0.isel(i=[1]).drop_vars(["grid"]))
    assert len(df_oob) == 1

    # 2. Outer join of non-empty regular frame (on i) with empty ragged+extra-dim frame (on i, k)
    # -> k pos column is all-NaN in merged df, hitting `if not valid.any(): continue`
    @pipefunc(output_name="empty_c", mapspec="x[i] -> empty_c[i, j*]")
    def make_empty(x: int) -> list[int]:
        return []

    @pipefunc(output_name="out", mapspec="empty_c[i, j*], w[k] -> out[i, j*, k]")
    def use_empty(empty_c: int, w: int) -> int:
        return empty_c + w

    @pipefunc(output_name="reg", mapspec="x[i] -> reg[i]")
    def keep_x(x: int) -> int:
        return x

    ds_empty_extra = _map_dict(
        Pipeline([make_empty, use_empty, keep_x]),
        {"x": [1, 2], "w": [10, 20]},
    ).to_xarray()
    df_empty_extra = xarray_dataset_to_dataframe(ds_empty_extra)
    assert df_empty_extra["reg"].tolist() == [1, 2]


@pytest.mark.skipif(not has_polars, reason="polars not installed")
def test_polars_without_pyarrow_mixed_object_typeerror_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Object column causing pl.Series TypeError falls back to dtype=pl.Object."""
    from pipefunc.map.xarray import _ragged_pandas_to_polars

    pl = _block_pyarrow(monkeypatch)
    df = pd.DataFrame({"mixed": pd.Series(["text", 1, None], dtype=object)})
    pl_df = _ragged_pandas_to_polars(df)
    assert pl_df["mixed"].dtype == pl.Object
    assert pl_df["mixed"].to_list() == ["text", 1, None]
