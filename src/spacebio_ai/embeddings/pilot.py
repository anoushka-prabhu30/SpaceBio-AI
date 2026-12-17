"""Balanced exploratory PCA and fixed pathway mean pilot. Never runs a transformer."""

import hashlib
import resource
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize

from spacebio_ai.experiments.phase5 import A, T, config
from spacebio_ai.experiments.tracker import digest
from spacebio_ai.features.domain import membership

from . import load, store


def choose(obs: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    d = obs[obs.keep].sort_index()
    if not d.index.is_unique or d.groupby("sample_id", observed=True).size().min() < n:
        raise ValueError("Not enough distinct barcodes")
    return (
        d.groupby("sample_id", observed=True)
        .sample(n=n, random_state=seed)
        .sort_index()
    )


def run() -> None:
    t = time.perf_counter()
    cfg = config("phase5_experiments")
    seed = cfg["seed"]
    files = [
        Path(p)
        for p in [
            "data/processed/atlas.h5ad",
            "configs/metabolism98.csv",
            "configs/phase5_experiments.yaml",
            "configs/pathways.yaml",
            __file__,
            "src/spacebio_ai/features/domain.py",
            "uv.lock",
        ]
    ]
    key = hashlib.sha256("".join(map(digest, files)).encode()).hexdigest()
    adata = ad.read_h5ad(files[0], backed="r")
    obs = choose(adata.obs, cfg["atlas_cells_per_sample"], seed)
    if len(obs) != 480 or obs.animal_id.nunique() != 8 or obs.tissue.nunique() != 3:
        raise ValueError("Atlas composition")
    ids = adata.obs_names.get_indexer(obs.index)
    order = np.argsort(ids)
    x = adata.X.to_memory()[ids[order], :][np.argsort(order)].astype("float32")
    adata.file.close()
    x = normalize(x, norm="l1", copy=False)
    x.data = np.log1p(1e4 * x.data)
    groups = membership(
        adata.var, pd.read_csv(files[1]), config("pathways")["minimum_unique_genes"]
    )
    stats = []
    coords = obs[
        ["sample_id", "animal_id", "tissue", "technical_batch", "condition", "genes"]
    ].copy()
    for method, width in [("PCA", 20), ("pathways", len(groups))]:
        start = time.perf_counter()
        path = A / f"atlas_{method}.parquet"
        try:
            frame = load(path, key, obs.index, width)
            hit = True
        except (FileNotFoundError, ValueError):
            if method == "PCA":
                z = PCA(
                    n_components=20, svd_solver="arpack", random_state=seed
                ).fit_transform(x)
            else:
                z = np.column_stack(
                    [
                        np.asarray(x[:, adata.var_names.get_indexer(g)].mean(1)).ravel()
                        for g in groups.values()
                    ]
                )
                z = StandardScaler().fit_transform(z)
            frame = pd.DataFrame(
                z,
                index=obs.index,
                columns=list(groups)
                if method == "pathways"
                else [f"PC{i + 1}" for i in range(width)],
            )
            store(frame, path, key)
            hit = False
        elapsed = time.perf_counter() - start
        v = frame.to_numpy()
        labels = KMeans(n_clusters=8, n_init=10, random_state=seed).fit_predict(v)
        coords[method + "_cluster"] = labels
        coords[[method + "_x", method + "_y"]] = (
            v[:, :2] if method == "PCA" else PCA(2).fit_transform(v)
        )
        neighbors = (
            NearestNeighbors(n_neighbors=15).fit(v).kneighbors(return_distance=False)
        )
        if method == "PCA":
            ref = neighbors
        overlap = np.mean(
            [len(set(a) & set(b)) / 15 for a, b in zip(ref, neighbors, strict=True)]
        )
        for k in ["sample_id", "tissue", "technical_batch", "condition", "animal_id"]:
            stats.append(
                {
                    "method": method,
                    "width": width,
                    "n": len(obs),
                    "factor": k,
                    "nmi": normalized_mutual_info_score(obs[k], labels),
                    "ari": adjusted_rand_score(obs[k], labels),
                    "silhouette": silhouette_score(v, obs[k]),
                    "pca_neighbor_overlap": overlap,
                    "cached": hit,
                    "transform_s": elapsed,
                    "bytes": path.stat().st_size,
                }
            )
    coords.to_csv(T / "atlas_pilot.csv")
    pd.DataFrame(stats).assign(
        wall_s=time.perf_counter() - t,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    ).to_csv(T / "atlas_metrics.csv", index=False)


if __name__ == "__main__":
    run()
