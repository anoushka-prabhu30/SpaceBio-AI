"""Report all prespecified results and preserve their source hashes."""

import importlib.metadata as md
import json
import os
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from spacebio_ai.features.domain import membership

from .phase5 import A, F, T, config, validate
from .tracker import digest


def matrix(d: pd.DataFrame, title: str, note: str, name: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.7), layout="constrained")
    ax.imshow(d, vmin=0, vmax=1, cmap="RdBu", aspect="auto")
    for (i, j), v in np.ndenumerate(d.to_numpy()):
        ax.text(
            j,
            i,
            f"{v:.3f}",
            ha="center",
            va="center",
            color="white" if abs(v - 0.5) > 0.32 else "#18243a",
        )
    ax.set_xticks(range(len(d.columns)), d.columns)
    ax.set_yticks(range(len(d)), d.index)
    ax.set_title(title, weight="bold", pad=12)
    fig.supxlabel(note, fontsize=9)
    fig.savefig(F / f"{name}.png", dpi=160)
    plt.close(fig)


def charts() -> None:
    F.mkdir(exist_ok=True, parents=True)
    b = pd.read_csv("reports/phase5_model_comparison.csv")
    f = pd.read_csv(T / "folds.csv").query("analysis=='primary'")
    preds = pd.read_csv(T / "predictions.csv")
    p = preds.query("analysis=='primary'").copy()
    matrix(
        f.pivot(index="feature", columns="fold", values="auroc").rename(
            columns={
                "mission_RR-1": "RR-1 (6)",
                "mission_RR-3": "RR-3 (12)",
                "mission_RR-6": "RR-6 (39)",
            }
        ),
        "Held-mission AUROC",
        "57 source proxies • Inductive fits • Reused development missions",
        "mission",
    )
    d = b.query("average=='macro'").pivot(
        index="feature", columns="analysis", values="auroc"
    )
    d["pooled"] = (
        b.query("average=='pooled' and analysis=='primary'").set_index("feature").auroc
    )
    matrix(
        d[["primary", "pooled", "grouped", "sensitivity", "stress"]],
        "AUROC across evaluation designs",
        "Primary, pooled and mixed n=57 • Sensitivity n=51 • RR-9 n=9, year confounded",
        "design",
    )
    primary = b.query("average=='macro' and analysis=='primary'").set_index("feature")
    matrix(
        primary[["auroc", "ap", "balanced_accuracy", "brier"]],
        "Ranking, decisions and probability error",
        "57 proxies, equal mission weights • Brier is better when lower",
        "metrics",
    )
    p["bin"] = pd.cut(p.score, np.linspace(0, 1, 5), include_lowest=True)
    p.groupby(["feature", "bin"], observed=True).agg(
        n=("truth", "size"), mean=("score", "mean"), observed=("truth", "mean")
    ).to_csv(T / "calibration.csv")
    shift = p.groupby(["feature", "mission"]).agg(
        n=("truth", "size"),
        test=("distance", "mean"),
        train=("train_distance", "mean"),
        mean_score=("score", "mean"),
    )
    shift["ratio"] = shift.test / shift.train
    shift.to_csv(T / "shift.csv")
    c = pd.read_csv(T / "coefficients.csv").query("analysis=='primary'")
    old = (
        pd.read_csv("reports/selected_features.csv")
        .query("analysis=='primary' and feature=='top25'")
        .rename(columns={"feature_id": "id"})
    )
    st = []
    for key, d0 in pd.concat([old, c]).groupby("feature"):
        for (a, x), (h, y) in combinations(d0.groupby("fold"), 2):
            u = x.set_index("id").weight
            v = y.set_index("id").weight
            shared = u.index.intersection(v.index)
            st.append(
                (
                    key,
                    a,
                    h,
                    len(shared),
                    len(shared) / len(u.index.union(v.index)),
                    (np.sign(u[shared]) == np.sign(v[shared])).mean(),
                )
            )
    s = pd.DataFrame(
        st, columns=["feature", "a", "b", "common", "jaccard", "same_sign"]
    )
    s.to_csv(T / "stability.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    shift.ratio.unstack().dropna().plot.barh(ax=ax[0])
    ax[0].set_title("Test / training feature displacement")
    ax[0].axvline(1, color="black", ls=":")
    s.groupby("feature").jaccard.mean().plot.barh(ax=ax[1], color="#1a7676")
    ax[1].set_title("Mean pairwise feature overlap")
    fig.supxlabel(
        "Three mission folds • 57 sources • Pathway membership is fixed by construction",
        fontsize=9,
    )
    fig.savefig(F / "shift_stability.png", dpi=160)
    plt.close(fig)
    obs = pd.read_csv(T / "atlas_pilot.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    for ax, k in zip(axes, ["PCA", "pathways"], strict=True):
        for t, part in obs.groupby("tissue"):
            ax.scatter(part[k + "_x"], part[k + "_y"], s=8, alpha=0.68, label=t)
        ax.set(title=k, xlabel="PC1", ylabel="PC2")
        ax.legend(fontsize=8)
    fig.supxlabel(
        "480 barcodes • 20 per specimen • Eight mice • No pretrained embeddings",
        fontsize=9,
    )
    fig.savefig(F / "atlas.png", dpi=160)
    plt.close(fig)
    u = pd.read_csv("configs/metabolism98.csv")
    scope = pd.read_csv("configs/metabolism98_scope.csv").set_index("pathway")
    scope["named"] = u.groupby("pathway").symbol.nunique()
    for k, path in [
        ("atlas", "reports/tables/atlas_features.csv"),
        ("liver", "reports/gene_mapping.csv"),
    ]:
        ann = pd.read_csv(path, index_col=0)
        scope[k] = pd.Series({key: len(v) for key, v in membership(ann, u, 1).items()})
    scope = scope.fillna(0)
    scope.to_csv(T / "coverage.csv")
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    scope[["named", "atlas", "liver"]].plot.barh(ax=ax)
    ax.set_title("Reactome 98 • unique named and mapped genes")
    ax.set_xlabel(
        "14 direct mouse metabolism children • missing participant names reduce coverage"
    )
    fig.savefig(F / "coverage.png", dpi=160)
    plt.close(fig)


def track() -> None:
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    import mlflow

    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    mlflow.set_experiment("SpaceBio-Phase5")
    inputs = validate()
    git = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    paths = [
        *F.glob("*.png"),
        *T.glob("*.csv"),
        *Path("reports").glob("phase5*.csv"),
        *Path("reports").glob("*inventory.csv"),
        *A.glob("atlas*"),
    ]
    for p in pd.read_csv("reports/phase5_resource_usage.csv").itertuples():
        if digest(Path(p.path)) != p.sha256:
            raise ValueError(p.path)
    with mlflow.start_run(
        run_name="inductive-" + inputs["reports/phase5_protocol.md"][:10]
    ) as run:
        record = {
            "experiment_id": run.info.experiment_id,
            "run_id": run.info.run_id,
            "git": git.stdout.strip() or None,
            "versions": {
                k: md.version(k)
                for k in [
                    "mlflow-skinny",
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "anndata",
                    "scipy",
                ]
            },
            "python": sys.version,
            "protocol": inputs,
            "foundation": config("foundation_models"),
            "models": config("phase5_experiments"),
            "outputs": {str(p): digest(p) for p in paths},
            "source": {
                str(p): digest(p)
                for p in [
                    *Path("src").rglob("*.py"),
                    *Path("scripts").glob("*.py"),
                    *Path("configs").glob("*.*"),
                    Path("uv.lock"),
                ]
            },
        }
        (T / "experiment.json").write_text(json.dumps(record, indent=2))
        mlflow.log_params(record["models"])
        for r in pd.read_csv("reports/phase5_model_comparison.csv").itertuples():
            mlflow.log_metrics(
                {
                    f"{r.analysis}.{r.average}.{r.feature}.{k}": getattr(r, k)
                    for k in ["auroc", "ap", "balanced_accuracy", "mcc", "brier"]
                }
            )
        mlflow.log_artifacts(str(T), "tables")
        mlflow.log_artifacts(str(F), "figures")
        for p in [
            "phase5_resource_usage.csv",
            "phase5_model_comparison.csv",
            "phase5_protocol.md",
            "foundation_model_inventory.csv",
        ]:
            mlflow.log_artifact("reports/" + p)
    if mlflow.get_run(record["run_id"]).info.status != "FINISHED":
        raise ValueError("Tracking incomplete")
    print(record["run_id"])


if __name__ == "__main__":
    charts()
    track()
