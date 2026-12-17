"""Frozen Phase 5 inductive benchmark. Do not write to Phase 4 outputs."""

import logging
import resource
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from spacebio_ai.evaluation.metrics import metrics, summarize
from spacebio_ai.features.domain import DomainView, membership, weights
from spacebio_ai.reliability import displacement

from .run import partitions
from .tracker import digest

T = Path("reports/tables/phase5")
A = Path("artifacts/phase5")
F = Path("reports/figures/phase5")


def validate() -> dict:
    hashes = {}
    for phase in (4, 5):
        for line in (
            Path(f"reports/phase{phase}_protocol.sha256").read_text().splitlines()
        ):
            h, p = line.split(maxsplit=1)
            if digest(Path(p)) != h:
                raise ValueError(p)
            hashes[p] = h
    return hashes


def config(name: str) -> dict:
    return yaml.safe_load(Path(f"configs/{name}.yaml").read_text())


def summarize_runs(d: pd.DataFrame) -> tuple:
    folds = pd.DataFrame(
        [
            dict(analysis=a, fold=f, feature=k, model=m, **metrics(s))
            for (a, f, k, m), s in d.groupby(["analysis", "fold", "feature", "model"])
        ]
    )
    return folds, summarize(d, folds)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    validate()
    A.mkdir(exist_ok=True, parents=True)
    T.mkdir(exist_ok=True, parents=True)
    cfg = config("phase5_experiments")
    g = pd.read_csv("reports/gene_mapping.csv", index_col=0).query("shared")
    paths = config("pathways")
    u = pd.read_csv(paths["source"])
    sets = membership(g, u, paths["minimum_unique_genes"])
    pd.DataFrame(
        [(k, v, g.loc[v, "symbol"]) for k, ids in sets.items() for v in ids],
        columns=["pathway", "id", "symbol"],
    ).to_csv(T / "members.csv", index=False)
    x = pd.read_parquet("data/processed/liver.parquet").T
    if set(x.columns) != set(g.index):
        raise ValueError("Gene mismatch")
    m = pd.read_csv("reports/sample_eligibility.csv", index_col=0)
    splits = pd.read_csv("reports/tables/splits.csv")
    pred = []
    coeff = []
    resources = []
    for analysis in ["primary", "sensitivity", "grouped", "stress"]:
        for fold, train, test in partitions(m, splits, analysis):
            logging.getLogger(__name__).info("%s %s", analysis, fold)
            a, b = x.loc[train.index], x.loc[test.index]
            y = train.condition.eq("Space Flight").astype(int).to_numpy()
            domains = train.project.to_numpy()
            for kind in cfg["views"]:
                meta = {
                    "analysis": analysis,
                    "fold": fold,
                    "feature": kind,
                    "model": "l2",
                }
                start = time.perf_counter()
                view = DomainView(kind, sets)
                z = view.fit(a, y, domains=domains).transform(a)
                t = time.perf_counter()
                head = LogisticRegression(
                    C=cfg["C"],
                    solver=cfg["solver"],
                    max_iter=cfg["max_iter"],
                    random_state=cfg["seed"],
                )
                head.fit(
                    z, y, sample_weight=weights(domains) if "balanced" in kind else None
                )
                u0 = time.perf_counter()
                target = view.transform(b)
                scores = head.predict_proba(target)[:, 1]
                stop = time.perf_counter()
                delta, baseline = displacement(z, target)
                for i, sid in enumerate(test.index):
                    pred.append(
                        {
                            **meta,
                            "sample_id": sid,
                            "score": scores[i],
                            "probability": scores[i],
                            "predicted": int(scores[i] > 0.5),
                            "truth": int(test.loc[sid, "condition"] == "Space Flight"),
                            "distance": delta[i],
                            "train_distance": baseline,
                            "mission": test.loc[sid, "project"],
                            "subject": test.loc[sid, "subject"],
                        }
                    )
                coeff.extend(
                    {**meta, "id": k, "weight": v}
                    for k, v in zip(view.names_, head.coef_[0], strict=True)
                )
                p = A / f"{analysis}_{fold}_{kind}.joblib"
                joblib.dump(Pipeline([("view", view), ("head", head)]), p, compress=1)
                np.testing.assert_allclose(
                    joblib.load(p).predict_proba(b)[:, 1], scores
                )
                resources.append(
                    {
                        **meta,
                        "n_train": len(y),
                        "n_test": len(b),
                        "features": z.shape[1],
                        "representation_s": t - start,
                        "fit_s": u0 - t,
                        "inference_s": stop - u0,
                        "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                        / 1024,
                        "bytes": p.stat().st_size,
                        "path": str(p),
                        "sha256": digest(p),
                    }
                )
    pd.DataFrame(resources).to_csv("reports/phase5_resource_usage.csv", index=False)
    pd.DataFrame(coeff).to_csv(T / "coefficients.csv", index=False)
    old = pd.read_csv("reports/out_of_fold_predictions.csv").query(
        "model=='prior' or (model=='l2' and feature in ['top25','panels','reactome'])"
    )
    d = pd.concat([old, pd.DataFrame(pred)], ignore_index=True)
    d.to_csv(T / "predictions.csv", index=False)
    folds, board = summarize_runs(d)
    folds.to_csv(T / "folds.csv", index=False)
    board["phase"] = np.where(board.feature.isin(cfg["views"]), 5, 4)
    board.to_csv("reports/phase5_model_comparison.csv", index=False)


if __name__ == "__main__":
    main()
