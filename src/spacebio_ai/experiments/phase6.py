"""Replay, visualize and record the local replication."""

import json
import os
import platform
import resource
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spacebio_ai.evaluation.external import C, T, replicate, require
from spacebio_ai.experiments import diagnose
from spacebio_ai.reliability import deletion

from .tracker import digest

F = Path("reports/figures/phase6")
R = Path("reports")
P = C["primary"]
colors = ["#126782", "#c84d22", "#633c92", "#297552", "#9f4267"]


def figures() -> None:
    F.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.prop_cycle": matplotlib.cycler(color=colors),
        }
    )

    def save(file, title):
        plt.title(title, pad=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(F / (file + ".png"), dpi=240, bbox_inches="tight")
        plt.close()

    def heat(data, file, title, limit=1):
        fig, ax = plt.subplots(figsize=(8, 4))
        im = ax.imshow(data, cmap="Blues", vmin=0, vmax=limit, aspect="auto")
        ax.set_xticks(range(len(data.columns)), data.columns)
        ax.set_yticks(range(len(data)), data.index)
        for (i, j), v in np.ndenumerate(data.values):
            ax.text(
                j,
                i,
                f"{v:.2f}" if limit == 1 else str(v),
                ha="center",
                va="center",
                color="white" if v > limit * 0.55 else "#162d44",
            )
        fig.colorbar(im, ax=ax)
        save(file, title)

    pred = pd.read_csv(R / "external_predictions.csv")
    metrics = pd.read_csv(R / "external_metrics.csv").set_index("feature")
    prob = pred.pivot(index="feature", columns="source", values="probability")
    heat(
        prob, "predictions", "STS-135  ·  flight probability  ·  2 controls + 2 flight"
    )
    heat(
        metrics[["tn", "fp", "fn", "tp"]].rename(columns=str.upper),
        "confusion",
        "STS-135  ·  confusion counts  ·  n = 4",
        2,
    )
    d = pd.read_csv(T / "diagnostics.csv")
    labels = {k: f"{k}\n(n={len(g)})" for k, g in d.groupby("mission")}
    shift = pd.read_csv(T / "alarms.csv")
    heat(
        shift.pivot(index="method", columns="mission", values="flag")
        .div(d.mission.value_counts(), axis=1)
        .rename(columns=labels),
        "shift",
        "Share above training 95th percentile",
    )
    rr = d[d.mission == "RR-6"]
    for (arm, review), g in rr.groupby(["truth", "instrument_review"]):
        plt.scatter(
            g.reads / 1e6,
            g.probability,
            label=("Flight" if arm else "Ground")
            + (" · review" if review else "")
            + f" ({len(g)})",
            alpha=0.8,
        )
    plt.axhline(0.5, ls="--", color="grey")
    plt.xlabel("Endogenous library count (millions)")
    plt.ylabel("Flight probability")
    plt.legend()
    save("rr6", "RR-6  ·  all 39 called flight")
    b = pd.read_csv(T / "deletion.csv")
    for col, file, title in [
        ("mean_change", "perturbation", "Mean absolute probability change"),
        ("jaccard", "selection", "Jaccard overlap of selected features"),
        (
            "impact_rank",
            "contributions",
            "Rank correlation of mean absolute contributions",
        ),
    ]:
        _fig, ax = plt.subplots(figsize=(9, 4.5))
        for i, (kind, g) in enumerate(b.groupby("feature")):
            for j, (mission, u) in enumerate(g.groupby("mission")):
                vals = u[col].to_numpy()
                pos = j + (i - 1) * 0.24
                ax.scatter(
                    pos + np.linspace(-0.08, 0.08, len(vals)),
                    vals,
                    s=14,
                    alpha=0.65,
                    color=colors[i],
                    label=kind if j == 0 else None,
                )
                ax.hlines(vals.mean(), pos - 0.09, pos + 0.09, color="black")
        ax.set_xticks(range(3), [labels[k] for k in sorted(b.mission.unique())])
        ax.set_xlabel(
            "Held mission  ·  one dot per training deletion  ·  bars show means"
        )
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
        save(file, title)
    for file, title, x, y in [
        (
            "calibration",
            "Observed flight fraction by fixed probability bin",
            "mean_p",
            "observed",
        ),
        ("risk", "Selective error across fixed confidence floors", "coverage", "risk"),
    ]:
        _fig, ax = plt.subplots(figsize=(8, 4.5))
        for k, g in pd.read_csv(T / f"{file}.csv").groupby("mission"):
            ax.plot(
                g[x],
                g[y],
                "o-" if file == "risk" else "o",
                label=labels[k].replace("\n", " "),
                alpha=0.8,
            )
        if file == "calibration":
            ax.plot([0, 1], [0, 1], "--", color="grey")
        ax.set(
            xlim=(-0.04, 1.04), ylim=(-0.04, 1.04), xlabel=x.replace("_", " "), ylabel=y
        )
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
        save(file, title)
    folds = pd.read_csv(R / "tables/phase5/folds.csv").query("analysis=='primary'")
    for key in ["balanced_accuracy", "auroc"]:
        table = folds.pivot(index="feature", columns="fold", values=key).loc[
            metrics.index
        ]
        table.columns = [labels[k.removeprefix("mission_")] for k in table.columns]
        table[labels["STS-135"]] = metrics[key]
        heat(
            table,
            key,
            key.replace("_", " ").upper()
            + "  ·  held missions and external replication",
        )


def record() -> None:
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    import mlflow

    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    mlflow.set_experiment("SpaceBio-Phase6")
    files = [
        *T.glob("*.csv"),
        *T.glob("*.jsonl"),
        T / "receipt.json",
        *F.glob("*.png"),
        *R.glob("external_*"),
        *R.glob("phase6_*"),
        Path("configs/phase6_experiments.yaml"),
        R / "phase5_resource_usage.csv",
        *[
            R / (k + ".md")
            for k in [
                "distribution_shift",
                "calibration_analysis",
                "rr6_failure_analysis",
                "abstention_feasibility",
                "source_perturbation",
            ]
        ],
    ]
    with mlflow.start_run() as run:
        meta = {
            "run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "git": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "python": platform.python_version(),
            "machine": platform.machine(),
            "versions": {
                k: version(k)
                for k in [
                    "mlflow-skinny",
                    "scikit-learn",
                    "numpy",
                    "pandas",
                    "scipy",
                    "joblib",
                    "matplotlib",
                ]
            },
            "config": C,
            "files": {str(k): digest(k) for k in files},
        }
        mlflow.log_params(
            {
                "primary": P,
                "threshold": C["threshold"],
                "git": meta["git"],
                "protocol": digest(R / "phase6_protocol.md"),
            }
        )
        for row in pd.read_csv(R / "external_metrics.csv").to_dict("records"):
            name = row.pop("feature")
            mlflow.log_metrics({name + "." + k: v for k, v in row.items()})
        for path in files:
            mlflow.log_artifact(str(path), artifact_path=str(path.parent))
        (T / "experiment.json").write_text(json.dumps(meta, indent=2) + "\n")
        mlflow.log_dict(meta, "experiment.json")
    require(mlflow.get_run(meta["run_id"]).info.status == "FINISHED", "Tracking")


def main() -> None:
    rows = []
    for fn in [replicate, diagnose.run, deletion.run, figures]:
        start = time.perf_counter()
        fn()
        rows.append(
            {
                "task": fn.__module__ + "." + fn.__name__,
                "seconds": time.perf_counter() - start,
                "cumulative_peak_mib": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss
                / 1024,
            }
        )
    pd.DataFrame(rows).to_csv(R / "phase6_resource_usage.csv", index=False)
    record()


if __name__ == "__main__":
    main()
