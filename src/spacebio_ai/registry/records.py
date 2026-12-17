"""Build read-only registry records without unpickling any estimator."""

import json
import os
from pathlib import Path

import pandas as pd

from spacebio_ai.experiments.tracker import digest
from spacebio_ai.interpretability.frozen import WARNING, Attribution


def runs():
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=Path("mlruns").resolve().as_uri())
    rows = []
    for n in range(4, 8):
        j = json.loads(Path(f"reports/tables/phase{n}/experiment.json").read_text())
        j.get("config", {}).pop("artifacts", None)
        run = j.get("run_id")
        duration = memory = None
        metrics = {}
        if run and (Path("mlruns") / j["experiment_id"] / run).exists():
            r = client.get_run(run)
            duration = (r.info.end_time - r.info.start_time) / 1000
            metrics = r.data.metrics
        if n == 4:
            f = pd.read_csv("reports/fold_metrics.csv")
            duration = f.model_fit_s.sum() + f.inference_s.sum()
            memory = f.rss_highwater_mib.max()
            metrics = {"recorded_fits": len(f)}
        if n == 5:
            memory = pd.read_csv("reports/phase5_resource_usage.csv").peak_mib.max()
        if n == 6:
            memory = pd.read_csv(
                "reports/phase6_resource_usage.csv"
            ).cumulative_peak_mib.max()
        if n == 7:
            memory = j["metrics"]["peak_mib"]
        logged = duration if run else None
        if n == 5:
            duration = (
                pd.read_csv("reports/phase5_resource_usage.csv")[
                    ["representation_s", "fit_s", "inference_s"]
                ]
                .sum()
                .sum()
            )
        if n == 6:
            duration = pd.read_csv("reports/phase6_resource_usage.csv").seconds.sum()
        if n == 7:
            duration = j["metrics"]["seconds"]
        protocol = Path(
            f"reports/phase{n}_" + ("design.md" if n == 7 else "protocol.md")
        )
        rows.append(
            {
                "phase": n,
                "run_id": run or "Structured local benchmark",
                "git": j.get("git") or "Not recorded",
                "protocol": digest(protocol),
                "seconds": duration,
                "tracking_seconds": logged,
                "peak_mib": memory,
                "versions": json.dumps(j.get("versions", {"python": j.get("python")})),
                "configuration": json.dumps(
                    j.get(
                        "models",
                        j.get("config", {"background": "Training rows", "terms": 14}),
                    )
                ),
                "metrics": json.dumps(
                    {
                        k: v
                        for k, v in metrics.items()
                        if "auroc" in k or "balanced_accuracy" in k or n in (4, 7)
                    }
                ),
            }
        )
    return pd.DataFrame(rows)


def registry(files, experiments):
    cards = Path("reports/phase7_model_cards.md").read_text().split("## ")
    specs = {
        "pathway_balanced": "11 standardized metabolic pathways with mission weighting",
        "stable25": "25 directionally stable genes",
        "top25": "25 ANOVA-ranked genes",
        "panels": "3 exploratory biological panels",
    }
    records = []
    models = []
    for i, (k, desc) in enumerate(specs.items()):
        models.append(
            {
                "feature": k,
                "representation": desc,
                "card": cards[0]
                + "## "
                + cards[1]
                + "## "
                + cards[i + 2]
                + "## "
                + cards[-1],
                "input_schema": "STAR integer counts, exact ordered 57,186 GRCm39 IDs, mouse liver only",
                "status": "Research only",
                "threshold": 0.5,
                "coverage": "57,186 / 57,186 endogenous genes",
                "warning": WARNING,
            }
        )
    for line in (
        Path("reports/tables/phase7/explanations.jsonl").read_text().splitlines()
    ):
        a = Attribution.model_validate_json(line)
        if (
            a.feature not in specs
            or a.artifact not in files
            or not a.artifact.startswith(("artifacts/phase4/", "artifacts/phase5/"))
        ):
            raise ValueError("Unknown pipeline")
        n = int(a.artifact.split("/")[1][-1])
        p = experiments.loc[experiments.phase == n].iloc[0]
        records.append(
            {
                "feature": a.feature,
                "sample_id": a.sample_id,
                "mission": a.mission,
                "base": a.baseline,
                "intercept": a.intercept,
                "score": a.score,
                "training_n": a.background_n,
                "sha256": files[a.artifact],
                "version": files[a.artifact][:12],
                "family": "L2 logistic regression",
                "protocol": p.protocol,
                "software": p.versions,
                "training": "RR-1, RR-3, RR-6 excluding held mission",
                "git": p.git,
            }
        )
    d = pd.DataFrame(records)
    if len(d) != 280 or d.duplicated(["feature", "sample_id"]).any():
        raise ValueError("Invalid explanations")
    return pd.DataFrame(models), d
