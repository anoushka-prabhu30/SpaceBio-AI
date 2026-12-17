"""Fold-specific count transformations with strict feature alignment."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from spacebio_ai.features import panels

META = [
    "age_label",
    "strain",
    "sex",
    "days",
    "instrument",
    "preservation",
    "habitat",
    "project",
]


def groups(mapping: pd.DataFrame) -> dict:
    unique = mapping[~mapping.symbol.duplicated(keep=False) & mapping.symbol.notna()]
    reference = pd.read_csv("configs/reactome98.csv")
    return {
        "panels": panels(mapping),
        "reactome": {
            k: unique.index[unique.symbol.isin(g.symbol)].tolist()
            for k, g in reference.groupby("pathway")
        },
    }


def logcounts(x: pd.DataFrame) -> np.ndarray:
    a = x.to_numpy(dtype=float)
    sums = a.sum(1)
    if not np.isfinite(a).all() or (a < 0).any() or (sums <= 0).any():
        raise ValueError("Invalid counts")
    return np.log1p(a * (1e6 / sums[:, None]))


def ranking(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    scores = f_classif(x, y)[0]
    return np.argsort(-np.nan_to_num(scores, nan=-1), kind="stable")


class SelectCounts(TransformerMixin, BaseEstimator):
    def __init__(self, kind: str, coding=None, sets=None, seed=42):
        self.kind = kind
        self.coding = coding
        self.sets = sets
        self.seed = seed

    def base(self, x: pd.DataFrame) -> np.ndarray:
        if not x.columns.equals(self.columns_):
            raise ValueError("Gene mismatch")
        z = logcounts(x)
        if self.sets:
            z = np.column_stack([z[:, indices].mean(1) for indices in self.indices_])
        return z

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        if not X.columns.is_unique:
            raise ValueError("Duplicate genes")
        self.columns_ = X.columns
        names = X.columns
        if self.sets:
            self.indices_ = [names.get_indexer(ids) for ids in self.sets.values()]
            if any(len(a) == 0 or min(a) < 0 for a in self.indices_):
                raise ValueError("Incomplete set")
            names = pd.Index(self.sets)
        a = self.base(X)
        keep = np.ptp(a, axis=0) > 0
        if self.kind == "coding":
            keep &= names.isin(self.coding)
        ids = np.flatnonzero(keep)
        if self.kind.startswith("top"):
            ids = ids[ranking(a[:, ids], y)[: int(self.kind[3:])]]
        elif self.kind == "random25":
            ids = np.random.default_rng(self.seed).choice(ids, 25, replace=False)
        if not len(ids):
            raise ValueError("No variable features")
        self.ids_ = ids
        self.names_ = names[ids].to_numpy()
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.base(X)[:, self.ids_]


def transformer(kind: str, coding, sets, seed: int) -> Pipeline:
    if kind == "metadata":
        return Pipeline(
            [
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ("scale", StandardScaler()),
            ]
        )
    if kind in {"prior", "qc"}:
        return Pipeline([("scale", StandardScaler())])
    steps = [
        (
            "genes",
            SelectCounts(
                kind, coding if kind == "coding" else None, sets.get(kind), seed
            ),
        ),
        ("scale", StandardScaler()),
    ]
    if kind == "pca5":
        steps.append(
            ("pca", PCA(n_components=5, svd_solver="randomized", random_state=seed))
        )
    return Pipeline(steps)
