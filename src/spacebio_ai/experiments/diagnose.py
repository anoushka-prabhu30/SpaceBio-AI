"""Held-mission diagnostics and prediction replay."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from spacebio_ai.evaluation.external import C, T, cohort, infer, isa, require
from spacebio_ai.experiments.run import partitions
from spacebio_ai.experiments.tracker import digest
from spacebio_ai.features.benchmark import logcounts
from spacebio_ai.interpretability.linear import explain
from spacebio_ai.reliability.shift import coverage, distances


def run() -> None:
    x, _e = cohort()
    ext = pd.read_csv("reports/external_predictions.csv")
    pd.testing.assert_frame_equal(infer(x), ext[infer_columns()], atol=1e-12, rtol=0)
    m = pd.read_csv("reports/sample_eligibility.csv", index_col="sample_id")
    counts = pd.read_parquet("data/processed/liver.parquet").T
    s = pd.read_csv("reports/tables/splits.csv")
    old = pd.read_csv("reports/tables/phase5/predictions.csv")
    artifacts = pd.read_csv("reports/phase5_resource_usage.csv").set_index("path")
    for path, h in artifacts.sha256.items():
        require(digest(Path(path)) == h, path)
    paths = []
    shifts = []
    risks = []
    explanations = []
    for analysis in ["primary", "stress", "external"]:
        for fold, tr, te in partitions(
            m, s, "stress" if analysis == "external" else analysis
        ):
            external = analysis == "external"
            name = "STS-135" if external else te.project.iloc[0]
            path = (
                C["artifacts"][C["primary"]]
                if external
                else f"artifacts/phase5/{analysis}_{fold}_pathway_balanced.joblib"
            )
            pipe = joblib.load(path)
            data = x if external else counts.loc[te.index]
            require(
                not set(data.index) & set(tr.index) and tr.eligible.all(), "Overlap"
            )
            z = pipe[0].transform(data)
            train = pipe[0].transform(counts.loc[tr.index])
            p = pipe.predict_proba(data)[:, 1]
            r = (
                ext
                if external
                else old[(old.analysis == analysis) & (old.fold == fold)]
            )
            r = r[r.feature == C["primary"]].set_index("sample_id").loc[data.index]
            np.testing.assert_allclose(p, r.probability, atol=1e-12, rtol=0)
            err = (p > 0.5) != r.truth.to_numpy()
            shift = distances(train, z, C["shift_quantile"])
            shifts.append(
                shift.assign(
                    mission=name, sample_id=data.index[shift.row], error=err[shift.row]
                )
            )
            for floor in [
                0.5,
                0.55,
                0.6,
                0.65,
                0.7,
                C["confidence_floor"],
                0.8,
                0.85,
                0.9,
                0.95,
                1,
            ]:
                risks.append(dict(mission=name, n=len(p), **coverage(p, err, floor)))
            explanations.extend(v.model_dump_json() for v in explain(pipe, data))
            frame = pd.DataFrame(z, index=data.index, columns=pipe[0].names_)
            paths.append(
                frame.assign(
                    mission=name,
                    probability=p,
                    truth=r.truth,
                    error=err,
                    median_log=np.median(logcounts(data), axis=1),
                    mean_log=logcounts(data).mean(1),
                    bin=np.minimum(3, (4 * p).astype(int)),
                )
            )
    (T / "explanations.jsonl").write_text("\n".join(explanations) + "\n")
    d = pd.concat(paths).rename_axis("sample_id")
    a = isa(245)[1]
    rr = m[m.eligible & m.project.eq("RR-6")]
    require(
        (
            a.loc[rr.index, "Parameter Value[sequencing instrument]"] == rr.instrument
        ).all(),
        "Instrument conflict",
    )
    detail = d.join(
        m[
            [
                "instrument",
                "instrument_review",
                "days",
                "location",
                "dissection",
                "reads",
                "detected",
                "strain",
                "age_label",
                "habitat",
                "collection_date",
            ]
        ]
    )
    sources = (
        pd.read_csv(T / "sources.csv", index_col=0)
        .loc[x.index]
        .rename(columns={"platform": "instrument"})
    )
    detail.update(sources[["reads", "detected", "instrument", "habitat"]])
    detail.to_csv(T / "diagnostics.csv")
    d.groupby(["mission", "bin"]).agg(
        n=("truth", "size"), observed=("truth", "mean"), mean_p=("probability", "mean")
    ).to_csv(T / "calibration.csv")
    pd.DataFrame(risks).to_csv(T / "risk.csv", index=False)
    h = pd.concat(shifts)
    h.to_csv(T / "distances.csv", index=False)
    h.assign(
        false_alarm=h.flag & ~h.error,
        miss=h.error & ~h.flag,
        accepted_error=h.error & ~h.flag,
        accepted=~h.flag,
    ).groupby(["mission", "method"])[
        ["flag", "false_alarm", "miss", "accepted"]
    ].sum().to_csv(T / "alarms.csv")
    sets = pipe[0].sets
    pd.DataFrame(
        [
            {"pathway": k, "required": len(v), "present": x.columns.isin(v).sum()}
            for k, v in sets.items()
        ]
    ).to_csv(T / "coverage.csv", index=False)


def infer_columns() -> list[str]:
    return ["sample_id", "feature", "score", "probability", "predicted"]


if __name__ == "__main__":
    run()
