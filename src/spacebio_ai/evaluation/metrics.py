"""Positive class is flight."""

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn import metrics as sk


class Prediction(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    sample_id: str = Field(min_length=1)
    truth: int = Field(ge=0, le=1)
    score: float
    probability: float | None = Field(default=None, ge=0, le=1)
    predicted: int = Field(ge=0, le=1)


def metrics(d: pd.DataFrame) -> dict:
    y = d.truth.to_numpy()
    p = d.predicted.to_numpy()
    tn, fp, fn, tp = sk.confusion_matrix(y, p, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "n": len(y),
        "prevalence": y.mean(),
        "auroc": sk.roc_auc_score(y, d.score) if both else np.nan,
        "ap": sk.average_precision_score(y, d.score) if both else np.nan,
        "balanced_accuracy": sk.balanced_accuracy_score(y, p) if both else np.nan,
        "accuracy": np.mean(y == p),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "f1": sk.f1_score(y, p, zero_division=0),
        "mcc": sk.matthews_corrcoef(y, p) if both else np.nan,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "brier": sk.brier_score_loss(y, d.probability)
        if d.probability.notna().all()
        else np.nan,
    }


def summarize(pred: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    keys = ["analysis", "feature", "model"]
    results = []
    for key, block in pred.groupby(keys):
        base = dict(zip(keys, key, strict=True))
        if block.sample_id.duplicated().any():
            raise ValueError("Repeated predictions")
        f = folds[
            (folds.analysis == key[0])
            & (folds.feature == key[1])
            & (folds.model == key[2])
        ]
        summary = metrics(block)
        results.append({**base, "average": "pooled", **summary})
        results.append(
            {
                **base,
                "average": "macro",
                "n": len(block),
                **{
                    k: f[k].mean()
                    for k in summary
                    if k not in ["n", "tn", "fp", "fn", "tp"]
                },
            }
        )
    return pd.DataFrame(results).sort_values(
        ["analysis", "average", "auroc"], ascending=[True, True, False]
    )
