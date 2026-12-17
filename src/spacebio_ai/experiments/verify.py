"""Replay trusted local pipeline bundles without training or model selection."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from spacebio_ai.evaluation.metrics import metrics

from .run import data
from .tracker import TABLE, digest


def main() -> None:
    info = json.loads((TABLE / "experiment.json").read_text())
    for key in ("inputs", "artifacts", "outputs"):
        for name, value in info[key].items():
            if digest(Path(name)) != value:
                raise ValueError(name)
    p = pd.read_csv("reports/out_of_fold_predictions.csv")
    x = pd.read_parquet("data/processed/liver.parquet").T
    m = pd.read_csv("reports/sample_eligibility.csv", index_col=0)
    count = 0
    for path in info["artifacts"]:
        key = Path(path).stem
        block = p[p.analysis.replace({"controls": "primary"}) + "_" + p.fold == key]
        bundle = joblib.load(path)
        for (kind, model), z in block.groupby(["feature", "model"]):
            pipe = bundle[kind + "_" + model]
            inputs = data(kind, m.loc[z.sample_id], x)
            scores = (
                pipe.decision_function(inputs)
                if model == "svm"
                else pipe.predict_proba(inputs)[:, 1]
            )
            np.testing.assert_allclose(scores, z.score, rtol=1e-6, atol=1e-8)
            count += len(z)
    if count != len(p):
        raise ValueError("Missing predictions")
    strata = p.query("analysis=='primary' and mission=='RR-6'").join(
        m[["days"]], on="sample_id"
    )
    rows = [
        {"feature": k, "model": model, "days": days, **metrics(z)}
        for (k, model, days), z in strata.groupby(["feature", "model", "days"])
    ]
    pd.DataFrame(rows).to_csv(TABLE / "rr6_strata.csv", index=False)
    print(f"Replayed {count} scores from {len(info['artifacts'])} bundles")


if __name__ == "__main__":
    main()
