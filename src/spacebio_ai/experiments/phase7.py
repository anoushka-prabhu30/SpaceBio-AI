"""Rebuild Phase 7 offline from the original frozen models."""

import os

os.environ.setdefault("NUMBA_CPU_NAME", "generic")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import json
import resource
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from spacebio_ai.evaluation.external import require
from spacebio_ai.interpretability.biology import biology
from spacebio_ai.interpretability.frozen import WARNING, F, T, explain_all, integrity
from spacebio_ai.interpretability.plots import draw

from .tracker import digest


def gene_links(d, ann):
    links = pd.read_csv("configs/ensembl_phase7.csv", index_col=0)
    g = pd.read_csv("reports/gene_mapping.csv", index_col=0)
    gene = d[d.feature.isin(["top25", "stable25"])]
    require(set(links.index) == set(gene.term), "Lookup mismatch")
    labels = links.join(g.symbol).join(
        ann.groupby("gene_id").pathway.agg(lambda x: "|".join(sorted(set(x))))
    )
    labels["lookup"] = (
        "https://www.ensembl.org/Mus_musculus/Gene/Summary?g=" + labels.index
    )
    require(
        labels.symbol.eq(labels.display_name).all()
        and labels.assembly_name.eq("GRCm39").all(),
        "Annotation conflict",
    )
    labels.to_csv(T / "model_genes.csv")
    gene.assign(importance=gene.shap.abs()).groupby(
        ["mission", "feature", "term"]
    ).importance.mean().reset_index().join(labels.symbol, on="term").sort_values(
        ["mission", "feature", "importance"], ascending=[True, True, False]
    ).to_csv(T / "gene_importance.csv", index=False)
    rr = d.query("mission=='RR-6' and feature=='pathway_balanced'").merge(
        pd.read_csv("reports/sample_eligibility.csv")[
            ["sample_id", "days", "instrument_review"]
        ],
        validate="many_to_one",
    )
    rr.groupby(["days", "truth", "instrument_review", "term"]).agg(
        n=("sample_id", "size"),
        mean_score=("score", "mean"),
        mean_shap=("shap", "mean"),
        min_score=("score", "min"),
    ).to_csv(T / "rr6_strata.csv")


def main():
    import mlflow

    T.mkdir(exist_ok=True, parents=True)
    F.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    files = integrity()
    x = pd.read_parquet("data/processed/liver.parquet").T
    m = pd.read_csv("reports/sample_eligibility.csv", index_col=0)
    d = explain_all(x, m, files)
    net, c, ann = biology(x, m)
    gene_links(d, ann)
    draw(d, net, c)
    for p in [
        Path("uv.lock"),
        Path("reports/phase7_design.md"),
        Path("configs/immune98.csv"),
        Path("configs/ensembl_phase7.csv"),
        Path("reports/tables/phase6/receipt.json"),
        Path(__file__).relative_to(Path.cwd()),
        *Path("src/spacebio_ai/interpretability").glob("*.py"),
    ]:
        files[str(p)] = digest(p)
    results = [
        *T.glob("*.csv"),
        *T.glob("*.graphml"),
        T / "schema.json",
        T / "explanations.jsonl",
        *F.glob("*.png"),
        Path("artifacts/phase7/review.html"),
    ]
    metrics = {
        "seconds": time.perf_counter() - start,
        "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "explanations": d.groupby(["sample_id", "feature"]).ngroups,
        "max_residual": float(
            d.groupby(["sample_id", "feature"])
            .apply(lambda a: abs(a.base.iloc[0] + a.shap.sum() - a.score.iloc[0]))
            .max()
        ),
        "terms": len(net),
        "edges": len(net.edges),
    }
    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    mlflow.set_experiment("SpaceBio-Phase7")
    with mlflow.start_run() as run:
        record = {
            "run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "git": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "inputs": files,
            "outputs": {str(p): digest(p) for p in results},
            "metrics": metrics,
            "warning": WARNING,
            "versions": {
                k: version(k)
                for k in [
                    "shap",
                    "gseapy",
                    "plotly",
                    "networkx",
                    "pydantic",
                    "scikit-learn",
                    "mlflow-skinny",
                    "numpy",
                    "pandas",
                    "scipy",
                ]
            },
        }
        mlflow.log_params(
            {
                "git": record["git"],
                "background": "training only",
                "reactome": 98,
                "family": 84,
                "adjustment": "BH",
                "warning": WARNING,
            }
        )
        mlflow.log_metrics(metrics)
        for p in [*results, Path("reports/phase7_design.md")]:
            mlflow.log_artifact(str(p), artifact_path=str(p.parent))
        mlflow.log_dict(record, "experiment.json")
        (T / "experiment.json").write_text(json.dumps(record, indent=2) + "\n")
    require(
        mlflow.get_run(record["run_id"]).info.status == "FINISHED", "Incomplete run"
    )


if __name__ == "__main__":
    main()
