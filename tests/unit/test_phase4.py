"""Synthetic fixtures only."""

import joblib
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.pipeline import Pipeline

from spacebio_ai.evaluation.metrics import Prediction, metrics
from spacebio_ai.experiments.run import permute
from spacebio_ai.features.benchmark import transformer
from spacebio_ai.models import estimator


def test_isolation_and_serialization(tmp_path):
    x = pd.DataFrame(
        np.random.default_rng(2).poisson(5, (24, 80)),
        columns=[f"g{i}" for i in range(80)],
    )
    y = np.tile([0, 1], 12)

    def fit():
        return Pipeline(
            [
                ("pre", transformer("top25", None, {}, 42)),
                ("model", estimator("l2", {"solver": "liblinear"}, 42)),
            ]
        ).fit(x.iloc[:18], y[:18])

    p = fit()
    before = p["pre"]["genes"].ids_.copy()
    mean = p["pre"]["scale"].mean_.copy()
    x.iloc[18:, 0] = 100000
    y[18:] = 1
    scores = p.predict_proba(x.iloc[18:])
    q = fit()
    np.testing.assert_array_equal(q["pre"]["genes"].ids_, before)
    np.testing.assert_array_equal(p["pre"]["scale"].mean_, mean)
    np.testing.assert_allclose(q.predict_proba(x.iloc[18:]), scores)
    joblib.dump(p, tmp_path / "model")
    np.testing.assert_allclose(
        joblib.load(tmp_path / "model").predict_proba(x.iloc[18:]), scores
    )
    with pytest.raises(ValueError):
        p.predict(x.iloc[:, :-1])
    with pytest.raises(ValueError):
        p.predict(x.assign(g1=np.nan))


def test_permutation_blocks():
    m = pd.DataFrame({"project": ["a"] * 4 + ["b"] * 2, "days": [1, 1, 2, 2, 1, 1]})
    y = np.array([0, 1, 1, 1, 0, 0])
    yp = permute(m, y, np.random.default_rng(4))
    np.testing.assert_array_equal(yp[2:], y[2:])
    assert yp.sum() == y.sum()


def test_metrics():
    a = pd.DataFrame(
        {
            "truth": [0, 0, 1, 1],
            "score": [0.1, 0.4, 0.35, 0.8],
            "probability": [0.1, 0.4, 0.35, 0.8],
            "predicted": [0, 0, 0, 1],
        }
    )
    result = metrics(a)
    assert result["auroc"] == 0.75 and result["balanced_accuracy"] == 0.75
    assert result["ap"] == pytest.approx(5 / 6)
    assert result["brier"] == pytest.approx(0.158125)
    assert np.isnan(metrics(a.iloc[:2])["auroc"])
    assert np.isnan(metrics(a.assign(probability=None))["brier"])


@pytest.mark.parametrize("value", [1.2, float("nan"), -1])
def test_schema(value):
    with pytest.raises(ValidationError):
        Prediction(sample_id="x", truth=1, score=value, probability=value, predicted=1)
