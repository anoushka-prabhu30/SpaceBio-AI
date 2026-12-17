"""Inductive features. Never center on a test cohort."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler, StandardScaler

from .benchmark import logcounts, ranking


def weights(domains: np.ndarray) -> np.ndarray:
    _, order, n = np.unique(domains, return_inverse=True, return_counts=True)
    return len(domains) / (len(n) * n[order])


def membership(annotations: pd.DataFrame, sets: pd.DataFrame, minimum: int) -> dict:
    unique = annotations[
        annotations.symbol.notna() & ~annotations.symbol.duplicated(keep=False)
    ]
    groups = {}
    for name, group in sets.groupby("pathway"):
        ids = unique.index[unique.symbol.isin(group.symbol)].tolist()
        if len(ids) >= minimum:
            groups[name] = ids
    return groups


def stable(z: np.ndarray, y: np.ndarray, domains: np.ndarray) -> np.ndarray:
    effects = []
    for domain in np.unique(domains):
        k = domains == domain
        if len(np.unique(y[k])) != 2:
            raise ValueError("Single arm domain")
        gap = z[k & (y == 1)].mean(0) - z[k & (y == 0)].mean(0)
        effects.append(gap / np.maximum(z[k].std(0), 1e-9))
    e = np.stack(effects)
    strength = np.where((e.min(0) > 0) | (e.max(0) < 0), np.abs(e).min(0), 0)
    ids = np.argsort(-strength, kind="stable")
    return ids[strength[ids] > 0][:25]


class DomainView(TransformerMixin, BaseEstimator):
    def __init__(self, kind: str, sets: dict):
        self.kind = kind
        self.sets = sets

    def expression(self, x: pd.DataFrame) -> np.ndarray:
        if not self.columns_.equals(x.columns):
            raise ValueError("Misaligned genes")
        a = logcounts(x)
        if "rank" in self.kind:
            a = rankdata(a, axis=1) / a.shape[1]
        return a

    def project(self, a: np.ndarray) -> np.ndarray:
        if not self.kind.startswith("pathway"):
            return a[:, self.ids_]
        if self.kind != "pathway_rank":
            a = self.gene_scale_.transform(a)
        return np.column_stack([a[:, ids].mean(1) for ids in self.ids_])

    def fit(self, X: pd.DataFrame, y: np.ndarray, domains=None):
        if X.columns.has_duplicates:
            raise ValueError("Duplicate genes")
        self.columns_ = X.columns
        a = self.expression(X)
        if self.kind.startswith("pathway"):
            self.ids_ = [X.columns.get_indexer(v) for v in self.sets.values()]
            if not self.ids_ or any(len(i) == 0 or min(i) < 0 for i in self.ids_):
                raise ValueError("Unmapped gene")
            self.names_ = list(self.sets)
            if self.kind != "pathway_rank":
                self.gene_scale_ = StandardScaler().fit(a)
        else:
            ids = np.flatnonzero(np.ptp(a, axis=0) > 0)
            if self.kind == "stable25":
                if domains is None:
                    raise ValueError("Training domains required")
                self.ids_ = ids[stable(a[:, ids], y, domains)]
            else:
                self.ids_ = ids[ranking(a[:, ids], y)[:25]]
            if not len(self.ids_):
                raise ValueError("No stable genes")
            self.names_ = X.columns[self.ids_].tolist()
        self.scale_ = (
            RobustScaler() if self.kind == "robust25" else StandardScaler()
        ).fit(self.project(a))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.scale_.transform(self.project(self.expression(X)))
