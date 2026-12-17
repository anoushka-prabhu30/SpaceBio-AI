"""Process sparse Cell Ranger counts sample by sample."""

import gzip
import logging

import anndata as ad
import numpy as np
import pandas as pd
from scipy import io, sparse

from . import cfg, out, raw, registry, tables


def fence(x: np.ndarray, direction: int) -> float:
    center = np.median(x)
    return float(center + direction * cfg.mad * 1.4826 * np.median(np.abs(x - center)))


def aggregate(x: sparse.csr_matrix, keep: np.ndarray) -> np.ndarray:
    if not keep.any():
        raise ValueError("No retained cells")
    return np.asarray(x[keep].sum(axis=0, dtype=np.int64)).ravel()


def run() -> None:
    pd.options.future.infer_string = False
    meta = registry().query("barcodes.notna()").copy()
    if (
        meta.groupby("animal_id").size().ne(3).any()
        or meta.duplicated(["animal_id", "tissue"]).any()
        or meta.groupby("animal_id").condition.nunique().max() != 1
    ):
        raise ValueError("Animal linkage")
    var = None
    blocks = []
    obs = []
    profiles = []
    summary = []
    for sid, row in meta.iterrows():
        logging.getLogger(__name__).info("Reading %s", sid)

        def path(suffix: str, sid=sid):
            (p,) = raw.glob(f"{sid}_*_{suffix}.gz")
            return p

        genes = pd.read_csv(
            path("features.tsv"),
            sep="\t",
            header=None,
            names=["id", "symbol", "kind"],
            index_col=0,
        )
        bc = pd.read_csv(path("barcodes.tsv"), header=None)[0]
        with gzip.open(raw / row.matrix) as stream:
            x = io.mmread(stream).T.tocsr().astype(np.int32)
        x.sort_indices()
        if blocks and not genes.equals(var):
            raise ValueError("Feature mismatch")
        var = genes
        if (
            x.shape != (len(bc), len(var))
            or bc.duplicated().any()
            or not var.index.is_unique
            or x.data.min() < 1
        ):
            raise ValueError(sid)
        d = pd.DataFrame(index=(sid + ":" + bc).to_numpy())
        for k in [
            "animal_id",
            "condition",
            "age",
            "sex",
            "strain",
            "technical_batch",
            "tissue",
            "accession",
        ]:
            d[k] = row[k]
        d["sample_id"] = sid
        d["counts"] = np.asarray(x.sum(1)).ravel()
        d["genes"] = np.diff(x.indptr)
        for name, pattern in [("mt", "^mt-"), ("ribo", r"^Rp[sl]\d")]:
            mask = var.symbol.str.contains(pattern, na=False).to_numpy(dtype=bool)
            d[name] = (
                100 * np.asarray(x[:, mask].sum(1)).ravel() / d.counts.clip(lower=1)
            )
        a, b = np.log1p(d.genes.to_numpy()), np.log1p(d.counts.to_numpy())
        low = fence(a, -1)
        high = fence(d.mt.to_numpy(), 1)
        d["low_complexity"] = a < low
        d["high_mt"] = d.mt > high
        d["doublet_flag"] = (a > fence(a, 1)) & (b > fence(b, 1))
        d["keep"] = (d.counts > 0) & ~(d.low_complexity & d.high_mt)
        profiles.append(aggregate(x, d.keep.to_numpy()))
        blocks.append(x)
        obs.append(d)
        summary.append(
            {
                "sample_id": sid,
                "before": len(d),
                "after": d.keep.sum(),
                "gene_floor": np.expm1(low),
                "mt_ceiling": high,
                "doublet_flags": d.doublet_flag.sum(),
                "low_complexity": d.low_complexity.sum(),
                "high_mt": d.high_mt.sum(),
                "median_genes": d.genes.median(),
                "median_mt": d.mt.median(),
                "median_counts": d.counts.median(),
                "median_ribo": d.ribo.median(),
                "outside_author_rules": (
                    (d.genes < 200) | (d.genes > 2500) | (d.mt > 50)
                ).sum(),
            }
        )
    frame = pd.concat(obs)
    frame.index.name = "cell_id"
    frame.to_parquet(out / "cells.parquet")
    summary = meta[["animal_id", "tissue", "condition", "technical_batch", "age"]].join(
        pd.DataFrame(summary).set_index("sample_id")
    )
    summary.to_csv("reports/qc_summary.csv")
    for col in [["animal_id"], ["tissue", "condition"]]:
        summary.groupby(col)[["before", "after"]].sum().to_csv(
            tables / f"retention_{col[0]}.csv"
        )
    pd.DataFrame(profiles, index=meta.index, columns=var.index).T.to_parquet(
        out / "pseudobulk.parquet"
    )
    var.to_csv(tables / "atlas_features.csv")
    atlas = ad.AnnData(sparse.vstack(blocks, format="csr"), obs=frame, var=var)
    ad.settings.allow_write_nullable_strings = True
    atlas.write_h5ad(out / "atlas.h5ad")
