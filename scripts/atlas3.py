"""Separate, deterministic PCA for the viewer. Never change original embedding columns."""

import json
import resource
import time
from importlib.metadata import version
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.sparse import csr_matrix

from spacebio_ai.experiments.tracker import digest
from spacebio_ai.storage.catalog import root, verify


def main():
    start = time.perf_counter()
    paths = [
        Path(p)
        for p in (
            "data/processed/atlas.h5ad",
            "reports/tables/embedding_combined.parquet",
            "reports/tables/hvg_combined.csv",
            "reports/tables/atlas_features.csv",
        )
    ]
    original = {
        p: h
        for h, p in (
            line.split(maxsplit=1)
            for line in Path("reports/derived.sha256").read_text().splitlines()
        )
    }
    hashes = {str(p): digest(p) for p in paths}
    if any(original[k] != h for k, h in hashes.items()):
        raise ValueError("Original evidence changed")
    atlas, emb, hvg, genes = paths
    z = pd.read_parquet(emb)
    names = pd.read_csv(genes)
    cols = pd.Index(names.id).get_indexer(pd.read_csv(hvg).gene)
    with h5py.File(atlas) as f:
        rows = pd.Index(f["obs/cell_id"].asstr()[:])
        if (
            not rows.is_unique
            or not z.index.is_unique
            or min(cols) < 0
            or not z.index.isin(rows).all()
        ):
            raise ValueError("Index mismatch")
        if not np.array_equal(f["var/id"].asstr()[:], names.id):
            raise ValueError("Gene mismatch")
        mat = f["X"]
        offsets = mat["indptr"][:]
        kept = rows.isin(z.index)
        x = np.empty((kept.sum(), len(cols)), dtype=np.float32)
        cursor = 0
        for i in range(0, len(rows), 1024):
            ptr = offsets[i : i + 1025]
            span = slice(ptr[0], ptr[-1])
            a = csr_matrix(
                (mat["data"][span], mat["indices"][span], ptr - ptr[0]),
                shape=(len(ptr) - 1, len(names)),
            )[kept[i : i + 1024]]
            lib = a.sum(axis=1).A1
            if (lib <= 0).any():
                raise ValueError("Empty observation")
            x[cursor : cursor + len(lib)] = np.log1p(
                a[:, cols].toarray() * (10000 / lib[:, None])
            )
            cursor += len(lib)
    x -= x.mean(0, dtype=np.float64)
    cov = np.zeros((len(cols), len(cols)))
    for block in np.array_split(x, 26):
        y = block.astype(np.float64)
        cov += y.T @ y
    values, vec = eigh(cov, subset_by_index=(len(cols) - 3, len(cols) - 1))
    vec = vec[:, ::-1]
    vec *= np.sign(vec[abs(vec).argmax(0), np.arange(3)])
    scores = x @ vec
    np.testing.assert_allclose(
        scores.T @ scores, np.diag(values[::-1]), rtol=1e-6, atol=0.001
    )
    coords = pd.DataFrame(scores, index=rows[kept], columns=["axis1", "axis2", "axis3"])
    z = z.sample(frac=1, random_state=42)
    z["rank_n"] = z.groupby("sample_id").cumcount()
    z = z.join(coords).sort_values(["rank_n", "sample_id"])
    out = Path("artifacts/viewer")
    out.mkdir(exist_ok=True)
    info = {
        "method": "Centered covariance PCA, 1500 frozen variable genes, log1p counts per 10000, largest absolute loading positive",
        "seed": 42,
        "randomness": "Only for sample ordering. Exact eigensolver.",
        "n": len(z),
        "variance_share": (values[::-1] / cov.trace()).tolist(),
        "inputs": hashes,
        "versions": {k: version(k) for k in ["scipy", "h5py", "pandas", "numpy"]},
        "outputs": {},
    }
    for mode in ("full", "portfolio"):
        verify(mode)
        orig = pd.read_parquet(root(mode) / "embedding.parquet")
        part = z.iloc[: len(orig)]
        for col in ["sample_id", "rank_n", "PC1", "PC2", "UMAP1", "UMAP2"]:
            np.testing.assert_array_equal(orig[col].values, part[col].values)
        t = orig.join(part[coords.columns].reset_index(drop=True))
        t["observation"] = ["cell-" + str(i) for i in range(len(t))]
        target = out / (mode + ".parquet")
        t.to_parquet(target, index=False, compression="zstd")
        info["outputs"][target.name] = digest(target)
    info.update(
        seconds=time.perf_counter() - start,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    (out / "pca.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
