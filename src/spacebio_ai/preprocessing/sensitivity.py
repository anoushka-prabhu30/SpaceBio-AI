"""Check duplicate count vectors and measure sensitivity to filtering."""

import hashlib

import anndata as ad
import numpy as np
import pandas as pd

from . import out, registry, tables


def run() -> None:
    a = ad.read_h5ad(out / "atlas.h5ad")
    x = a.X
    keys = []
    for start, stop in zip(x.indptr[:-1], x.indptr[1:], strict=True):
        h = hashlib.sha256(x.indices[start:stop].tobytes())
        h.update(x.data[start:stop].tobytes())
        keys.append(h.digest())
    duplicate = pd.Series(keys).duplicated(keep=False).to_numpy()
    cells = pd.read_parquet(out / "cells.parquet")
    cells["duplicate_profile"] = duplicate
    cells["barcode"] = cells.index.str.split(":").str[-1]
    cells["reused_barcode"] = cells.barcode.duplicated(keep=False)
    cells.to_parquet(out / "cell_qc.parquet")
    pb = pd.read_parquet(out / "pseudobulk.parquet")
    before = {}
    rows = []
    for sid in pb:
        mask = cells.sample_id.eq(sid).to_numpy(dtype=bool)
        total = np.asarray(x[mask].sum(0)).ravel()
        before[sid] = total
        keep = mask & cells.keep.to_numpy()
        if not np.array_equal(pb[sid], np.asarray(x[keep].sum(0)).ravel()):
            raise ValueError(sid)
        rows.append(
            (
                sid,
                duplicate[mask].sum(),
                cells.reused_barcode[mask].sum(),
                pb[sid].sum() / total.sum(),
                np.corrcoef(np.log1p(total), np.log1p(pb[sid]))[0, 1],
            )
        )
    pd.DataFrame(before, index=pb.index).to_parquet(out / "pseudobulk_before.parquet")
    pd.DataFrame(
        rows,
        columns=[
            "sample_id",
            "duplicate_profiles",
            "reused_barcode",
            "count_fraction",
            "log_correlation",
        ],
    ).to_csv(tables / "sensitivity.csv", index=False)
    m = registry().loc[pb.columns]
    if not m.index.equals(pb.columns):
        raise ValueError("Order")
    metrics = ["counts", "genes", "mt", "ribo"]
    cells.groupby("sample_id")[metrics].quantile(
        [0.05, 0.25, 0.5, 0.75, 0.95]
    ).rename_axis(["sample_id", "quantile"]).to_csv(tables / "qc_quantiles.csv")
