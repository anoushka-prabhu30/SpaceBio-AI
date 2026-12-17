"""Execute the frozen comparison in primary, sensitivity, grouped and stress order."""

import logging
import resource
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from spacebio_ai.evaluation.metrics import Prediction, metrics, summarize
from spacebio_ai.evaluation.splits import check
from spacebio_ai.features.benchmark import META, groups, logcounts, ranking, transformer
from spacebio_ai.interpretability import coefficients
from spacebio_ai.models import estimator
from spacebio_ai.reliability import displacement

from .tracker import ROOT, TABLE, digest, save, start


def partitions(m: pd.DataFrame, s: pd.DataFrame, analysis: str):
    prefix = {
        "primary": "mission_",
        "sensitivity": "mission_",
        "grouped": "subject_",
        "stress": "stress_only",
    }[analysis]
    for fold, d in s[s.fold.str.startswith(prefix)].groupby("fold"):
        parts = []
        for role in ["train", "test"]:
            ids = d[d.role == role].sample_id
            part = m.loc[ids]
            if analysis == "sensitivity":
                part = part[part.sensitivity_eligible]
            parts.append(part)
        train, test = parts
        check(train, test, analysis != "grouped")
        if not train.eligible.all() or (train.project == "RR-9").any():
            raise ValueError("Training contamination")
        if analysis == "stress":
            if not test.project.eq("RR-9").all() or not test.flight_ground.all():
                raise ValueError("Stress")
        elif not test.eligible.all():
            raise ValueError("Ineligible test")
        if (
            len(train) + len(test)
            != {"primary": 57, "sensitivity": 51, "grouped": 57, "stress": 66}[analysis]
        ):
            raise ValueError("Fold size")
        yield fold, train, test


def permute(train: pd.DataFrame, y: np.ndarray, rng) -> np.ndarray:
    result = y.copy()
    for ids in train.groupby(["project", "days"], dropna=False).indices.values():
        result[ids] = rng.permutation(y[ids])
    return result


def null_runs(train, test, x, cfg, models, fold) -> list:
    a = logcounts(x.loc[train.index])
    keep = a.ptp(axis=0) > 0 if hasattr(a, "ptp") else np.ptp(a, axis=0) > 0
    a = a[:, keep]
    b = logcounts(x.loc[test.index])[:, keep]
    rng = np.random.default_rng(cfg["seed"] + int(fold[-1]))
    rows = []
    for i in range(cfg["permutations"]):
        yp = permute(train, train.y.to_numpy(), rng)
        ids = ranking(a, yp)[:25]
        scale = transformer("qc", None, None, cfg["seed"])
        model = estimator("l2", models["l2"], cfg["seed"]).fit(
            scale.fit_transform(a[:, ids]), yp
        )
        scores = model.predict_proba(scale.transform(b[:, ids]))[:, 1]
        for sid, score in zip(test.index, scores, strict=True):
            rows.append(
                {
                    "repeat": i,
                    "fold": fold,
                    "sample_id": sid,
                    "truth": test.at[sid, "y"],
                    "probability": score,
                    "score": score,
                    "predicted": int(score > 0.5),
                }
            )
    return rows


def data(kind: str, part: pd.DataFrame, x: pd.DataFrame):
    if kind == "qc":
        return np.log1p(part[["reads", "detected"]].to_numpy())
    if kind == "metadata":
        return part[META].fillna("unrecorded").astype(str)
    if kind == "prior":
        return np.zeros((len(part), 1))
    return x.loc[part.index]


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    info = start()
    save(info)
    cfg = info["config"]
    models = info["models"]
    seed = cfg["seed"]
    m = pd.read_csv("reports/sample_eligibility.csv", index_col=0)
    m["y"] = m.condition.eq("Space Flight").astype(int)
    splits = pd.read_csv("reports/tables/splits.csv")
    x = pd.read_parquet("data/processed/liver.parquet").T
    g = pd.read_csv("reports/gene_mapping.csv", index_col=0).query("shared")
    if (
        set(x.columns) != set(g.index)
        or len(g) != 57186
        or not x.sum(axis=1).eq(m.loc[x.index, "reads"]).all()
    ):
        raise ValueError("Input alignment")
    coding = g.index[g.biotype == "protein_coding"]
    sets = groups(g)
    pd.DataFrame(
        [
            (k, v, i, g.at[i, "symbol"])
            for k, groupset in sets.items()
            for v, ids in groupset.items()
            for i in ids
        ],
        columns=["feature", "set", "id", "symbol"],
    ).to_csv(TABLE / "membership.csv", index=False)
    symbols = g.symbol.to_dict()
    scores = []
    predictions = []
    weights = []
    null = []
    members = []
    artifacts = {}
    for analysis in ["primary", "sensitivity", "grouped", "stress"]:
        for fold, train, test in partitions(m, splits, analysis):
            logging.getLogger(__name__).info(
                "%s %s %d/%d", analysis, fold, len(train), len(test)
            )
            key = f"{analysis}_{fold}"
            for role, part in [("train", train), ("test", test)]:
                members.append(
                    part[["subject", "project", "profile_hash"]].assign(
                        analysis=analysis, fold=fold, role=role
                    )
                )
            bundle = {}
            y = train.y.to_numpy()
            for kind in [
                "prior",
                *cfg["features"],
                *(cfg["controls"] if analysis == "primary" else []),
            ]:
                control = kind in cfg["controls"]
                algo = (
                    ["prior"]
                    if kind == "prior"
                    else ["l2"]
                    if control
                    else [k for k in models if k != "prior"]
                )
                pre = transformer(kind, coding, sets, seed)
                aa = data(kind, train, x)
                bb = data(kind, test, x)
                t = time.perf_counter()
                a = pre.fit_transform(aa, y)
                prep = time.perf_counter() - t
                t = time.perf_counter()
                b = pre.transform(bb)
                proj = time.perf_counter() - t
                dist, baseline = displacement(a, b)
                for name in algo:
                    meta = {
                        "analysis": "controls" if control else analysis,
                        "fold": fold,
                        "feature": kind,
                        "model": name,
                    }
                    clf = estimator(name, models[name], seed)
                    t = time.perf_counter()
                    clf.fit(a, y)
                    fit = time.perf_counter() - t
                    t = time.perf_counter()
                    svm = name == "svm"
                    vals = (
                        clf.decision_function(b) if svm else clf.predict_proba(b)[:, 1]
                    )
                    predict = time.perf_counter() - t
                    bundle[kind + "_" + name] = Pipeline([("pre", pre), ("model", clf)])
                    if name == "l2" and kind != "qc":
                        names = (
                            pre["onehot"].get_feature_names_out()
                            if kind == "metadata"
                            else np.array([f"PC{i + 1}" for i in range(5)])
                            if kind == "pca5"
                            else pre["genes"].names_
                        )
                        weights.append(coefficients(clf, names, meta, symbols))
                    rows = []
                    for sid, value, shift in zip(test.index, vals, dist, strict=True):
                        threshold = 0 if svm else 0.5
                        p = Prediction(
                            sample_id=sid,
                            truth=test.at[sid, "y"],
                            score=value,
                            probability=None if svm else value,
                            predicted=int(value > threshold),
                        )
                        rows.append(
                            {
                                **meta,
                                **p.model_dump(),
                                "subject": test.at[sid, "subject"],
                                "mission": test.at[sid, "project"],
                                "distance": shift,
                                "train_distance": baseline,
                                "threshold_gap": abs(value - threshold),
                            }
                        )
                    predictions.extend(rows)
                    scores.append(
                        {
                            **meta,
                            **metrics(pd.DataFrame(rows)),
                            "n_train": len(train),
                            "dimensions": a.shape[1],
                            "pre_fit_s": prep,
                            "model_fit_s": fit,
                            "transform_s": proj,
                            "inference_s": predict,
                            "rss_highwater_mib": resource.getrusage(
                                resource.RUSAGE_SELF
                            ).ru_maxrss
                            / 1024,
                        }
                    )
            path = ROOT / (key + ".joblib")
            joblib.dump(bundle, path, compress=1)
            artifacts[str(path)] = digest(path)
            if analysis == "primary":
                null.extend(null_runs(train, test, x, cfg, models, fold))
        if analysis == "primary":
            nd = pd.DataFrame(null)
            nd.to_csv(TABLE / "permuted_predictions.csv", index=False)
            pd.DataFrame(
                [
                    {"repeat": i, "fold": f, **metrics(d)}
                    for (i, f), d in nd.groupby(["repeat", "fold"])
                ]
            ).to_csv(TABLE / "permutations.csv", index=False)
        df = pd.DataFrame(predictions)
        results = pd.DataFrame(scores)
        df.to_csv("reports/out_of_fold_predictions.csv", index=False)
        results.to_csv("reports/fold_metrics.csv", index=False)
        summarize(df, results).to_csv("reports/model_leaderboard.csv", index=False)
        pd.concat(weights).to_csv("reports/selected_features.csv", index=False)
        pd.concat(members).to_csv(TABLE / "partitions.csv")
        info["artifacts"] = artifacts
        info["through"] = analysis
        save(info)


if __name__ == "__main__":
    main()
