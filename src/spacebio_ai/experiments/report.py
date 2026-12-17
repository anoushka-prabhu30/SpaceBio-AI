"""Derive descriptive comparisons from saved scores and coefficients."""

import json
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .tracker import FIG, TABLE, digest, save


def stability(w: pd.DataFrame) -> pd.DataFrame:
    pairs = []
    for kind, d in w[
        w.analysis.isin(["primary", "sensitivity"]) & ~w.feature.isin(["pca5"])
    ].groupby("feature"):
        runs = d.groupby(["analysis", "fold"])
        for ((a, f), left), ((b, h), right) in combinations(list(runs), 2):
            if a != b and f != h:
                continue
            u = left.set_index("feature_id")
            v = right.set_index("feature_id")
            ids = u.index.intersection(v.index)
            same = (
                np.sign(u.loc[ids, "weight"]) == np.sign(v.loc[ids, "weight"])
            ).mean()
            pairs.append(
                [
                    kind,
                    a,
                    b,
                    f,
                    h,
                    len(ids),
                    len(ids) / len(u.index.union(v.index)),
                    same,
                ]
            )
    return pd.DataFrame(
        pairs,
        columns=[
            "feature",
            "a",
            "b",
            "left",
            "right",
            "intersection",
            "jaccard",
            "sign_agreement",
        ],
    )


def paired(d: pd.DataFrame, keys: list) -> pd.DataFrame:
    return d[d.analysis == "primary"].merge(
        d[d.analysis == "sensitivity"],
        on=keys,
        suffixes=("_primary", "_sensitivity"),
        validate="1:1",
    )


def main() -> None:
    info = json.loads((TABLE / "experiment.json").read_text())
    if info["through"] != "stress":
        raise ValueError("Incomplete run")
    warnings = []
    for name, h in info["artifacts"].items():
        if digest(Path(name)) != h:
            raise ValueError("Local bundle changed")
        bundle = joblib.load(name)
        for key, pipe in bundle.items():
            clf = pipe["model"]
            if key.endswith(("_svm", "_l2")):
                warnings.append(
                    (Path(name).stem, key, int(np.max(clf.n_iter_)), int(clf.max_iter))
                )
    it = pd.DataFrame(warnings, columns=["bundle", "fit", "iterations", "limit"])
    it["limit_hit"] = it.iterations >= it.limit
    it.to_csv(TABLE / "convergence.csv", index=False)
    pred = pd.read_csv("reports/out_of_fold_predictions.csv")
    w = pd.read_csv("reports/selected_features.csv")
    folds = pd.read_csv("reports/fold_metrics.csv")
    board = pd.read_csv("reports/model_leaderboard.csv")
    st = stability(w)
    st.to_csv(TABLE / "stability.csv", index=False)
    w["positive"] = w.weight > 0
    w.groupby(["analysis", "feature", "feature_id", "symbol"], dropna=False).agg(
        folds=("weight", "size"),
        positive=("positive", "sum"),
        mean_rank=("rank", "mean"),
        mean_weight=("weight", "mean"),
    ).reset_index().sort_values(
        ["analysis", "feature", "folds", "mean_rank"],
        ascending=[True, True, False, True],
    ).to_csv(TABLE / "frequency.csv", index=False)
    paired(board, ["feature", "model", "average"]).to_csv(
        TABLE / "sensitivity_metrics.csv", index=False
    )
    matched = paired(pred, ["fold", "sample_id", "model", "feature"])
    matched["abs_change"] = (matched.score_primary - matched.score_sensitivity).abs()
    matched["switched"] = matched.predicted_primary != matched.predicted_sensitivity
    matched.groupby(["model", "feature", "fold"]).agg(
        n=("sample_id", "size"),
        mean_abs_change=("abs_change", "mean"),
        switches=("switched", "sum"),
    ).to_csv(TABLE / "paired_scores.csv")
    pred["error"] = pred.truth != pred.predicted
    pred["near"] = np.where(
        pred.model == "svm", np.nan, (pred.threshold_gap <= 0.1).astype(float)
    )
    pred.groupby(["analysis", "fold", "feature", "model"]).agg(
        n=("truth", "size"),
        errors=("error", "sum"),
        mean_probability=("probability", "mean"),
        score_sd=("score", "std"),
        median_gap=("threshold_gap", "median"),
        near=("near", "sum"),
        test_distance=("distance", "mean"),
        train_distance=("train_distance", "mean"),
    ).to_csv(TABLE / "reliability.csv")
    from .charts import render

    render(pred, folds, board, st)
    paths = [
        *FIG.glob("*.png"),
        *TABLE.glob("*.csv"),
        *[
            Path(f"reports/{k}.csv")
            for k in [
                "selected_features",
                "model_leaderboard",
                "out_of_fold_predictions",
                "fold_metrics",
            ]
        ],
    ]
    info["outputs"] = {str(p): digest(p) for p in paths}
    info["report_code"] = {
        str(p): digest(p) for p in Path("src/spacebio_ai/experiments").glob("*.py")
    }
    save(info)


if __name__ == "__main__":
    main()
