"""Reference distributions are fitted without target values or outcomes."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA


def distances(
    train: np.ndarray, test: np.ndarray, quantile: float = 0.95
) -> pd.DataFrame:
    center = train.mean(0)
    med = np.median(train, 0)
    mad = np.maximum(1.4826 * np.median(abs(train - med), 0), 1e-9)
    pc = PCA(3, svd_solver="full").fit(train)
    cov = LedoitWolf().fit(train)

    def measure(z, reference):
        nn = cdist(z, train)
        if reference:
            np.fill_diagonal(nn, np.inf)
        return {
            "displacement": abs(z - center).mean(1),
            "robust": (abs(z - med) / mad).mean(1),
            "mahalanobis": np.sqrt(cov.mahalanobis(z)),
            "nearest": nn.min(1),
            "residual": np.linalg.norm(
                z - pc.inverse_transform(pc.transform(z)), axis=1
            ),
        }

    ref = measure(train, True)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "method": k,
                    "distance": v,
                    "cut": np.quantile(ref[k], quantile),
                    "row": np.arange(len(v)),
                }
            )
            for k, v in measure(test, False).items()
        ],
        ignore_index=True,
    ).assign(flag=lambda d: d.distance > d.cut)


def coverage(p: np.ndarray, errors: np.ndarray, floor: float) -> dict:
    keep = np.maximum(p, 1 - p) >= floor
    return {
        "floor": floor,
        "accepted": keep.sum(),
        "coverage": keep.mean(),
        "risk": errors[keep].mean() if keep.any() else np.nan,
    }
