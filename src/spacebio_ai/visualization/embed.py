"""Fit independent sparse embeddings for each tissue and the combined atlas."""

import logging

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import normalized_mutual_info_score
from sklearn.preprocessing import normalize
from umap import UMAP

from spacebio_ai.preprocessing import cfg, out, tables


def run() -> None:
    a = ad.read_h5ad(out / "atlas.h5ad")
    frame = pd.read_parquet(out / "cells.parquet")
    if not frame.index.equals(a.obs_names):
        raise ValueError("Misaligned observations")
    results = []

    for key in ["combined", *frame.accession.unique()]:
        logging.getLogger(__name__).info("Embedding %s", key)
        subset = frame[frame.keep & ((key == "combined") | (frame.accession == key))]
        x = normalize(
            a.X[frame.index.get_indexer(subset.index)].astype("float32"),
            norm="l1",
            copy=False,
        )
        x.data = np.log1p(cfg.scale * x.data)
        mean = np.asarray(x.mean(0)).ravel()
        variance = np.asarray(x.multiply(x).mean(0)).ravel() - mean**2
        idx = np.argsort(-variance)[: cfg.hvg]
        pd.DataFrame({"gene": a.var_names[idx], "variance": variance[idx]}).to_csv(
            tables / f"hvg_{key}.csv", index=False
        )
        pca = PCA(n_components=cfg.pcs, svd_solver="arpack", random_state=cfg.seed)
        pcs = pca.fit_transform(x[:, idx])
        um = UMAP(
            n_neighbors=cfg.neighbors,
            random_state=cfg.seed,
            n_jobs=1,
            n_epochs=120,
            init="random",
        )
        coords = um.fit_transform(pcs)
        sparse.save_npz(out / f"graph_{key}.npz", um.graph_)
        data = subset[
            ["condition", "sample_id", "animal_id", "tissue", "technical_batch"]
        ].copy()
        data[["PC1", "PC2"]] = pcs[:, :2]
        data[["UMAP1", "UMAP2"]] = coords
        data["cluster"] = KMeans(
            n_clusters=cfg.clusters, n_init=5, random_state=cfg.seed
        ).fit_predict(pcs)
        data.to_parquet(tables / f"embedding_{key}.parquet")
        results.append(
            {
                "scope": key,
                "pc1": pca.explained_variance_ratio_[0],
                "pc2": pca.explained_variance_ratio_[1],
                **{
                    k: normalized_mutual_info_score(data.cluster, data[k])
                    for k in ["tissue", "condition", "technical_batch", "sample_id"]
                },
            }
        )
        pd.DataFrame(results).to_csv(tables / "embedding_summary.csv", index=False)
