"""Prepare compact offline search, reporting and display projections. No fitting."""

import json
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from spacebio_ai.experiments.tracker import digest
from spacebio_ai.storage.catalog import GENES, root, verify

OUT = Path("artifacts/viewer")


def source(k):
    return pd.read_parquet(root("portfolio") / (k + ".parquet"))


def build():
    verify("portfolio")
    meta = json.loads((OUT / "pca.json").read_text())
    tables = {}

    def save(k, d):
        path = OUT / f"{k}.parquet"
        d.to_parquet(path, index=False, compression="zstd")
        tables[k] = digest(path)

    items = []

    def add(kind, title, detail, url):
        items.append((kind, title, detail, url))

    samples = source("samples")
    for r in source("datasets").itertuples():
        add(
            "Dataset",
            r.accession,
            r.mission_id + " · " + r.tissue,
            "/datasets?accession=" + r.accession,
        )
        add("Tissue", r.tissue, r.accession, "/datasets?accession=" + r.accession)
    for m in samples.mission_id.unique():
        add("Mission", m, "Compare missions", "/missions?mission=" + m)
    for r in source("pathways").itertuples():
        add("Pathway", r.name, r.pathway, "/pathways?id=" + r.pathway)
    for k, v in [
        ("pathway_balanced", "Balanced pathways"),
        ("stable25", "Stable 25"),
        ("top25", "Top 25"),
        ("panels", "Biological panels"),
    ]:
        add("Model", v, "L2 logistic · " + k, "/predictions?model=" + k)
    for k in source("metrics").model.unique():
        add(
            "Algorithm",
            {
                "svm": "Linear SVM",
                "forest": "Random forest",
                "elastic": "Elastic net",
                "xgb": "XGBoost",
                "l2": "Logistic regression",
                "prior": "Prior",
            }.get(k, k),
            k,
            "/benchmarks?algorithm=" + k,
        )
    genes = pd.read_csv("reports/tables/atlas_features.csv").rename(
        columns={"id": "gene_id"}
    )
    g = (
        pd.concat([genes, source("model_genes"), source("annotations")])[
            ["gene_id", "symbol"]
        ]
        .dropna()
        .drop_duplicates("gene_id")
    )
    for i, s in g.values:
        add("Gene", s, i + (" · marker" if s in GENES else ""), "/genes?id=" + i)
    save(
        "search_index",
        pd.DataFrame(items, columns=["category", "title", "detail", "url"]),
    )
    scores = source("scores")
    points = []
    for keys, d in scores.groupby(["analysis", "feature", "model"]):
        for fold, group in [("pooled", d), *d.groupby("fold")]:
            if group.truth.nunique() < 2:
                continue
            x, y, _ = roc_curve(group.truth, group.score)
            p, r, _ = precision_recall_curve(group.truth, group.score)
            points.append(
                (
                    *keys,
                    fold,
                    len(group),
                    json.dumps([x.tolist(), y.tolist(), r.tolist(), p.tolist()]),
                )
            )
    save(
        "curves",
        pd.DataFrame(
            points, columns=["analysis", "feature", "model", "fold", "n", "points"]
        ),
    )
    c = pd.read_csv("reports/fold_metrics.csv").rename(
        columns={"model_fit_s": "fit_s", "rss_highwater_mib": "peak_mib"}
    )
    costs = pd.concat([c, pd.read_csv("reports/phase5_resource_usage.csv")])
    save(
        "costs",
        costs[
            ["analysis", "model", "feature", "fold", "fit_s", "inference_s", "peak_mib"]
        ],
    )
    g = source("gene_importance")
    freq = (
        g[g.mission != "STS-135"]
        .groupby(["term", "symbol"])
        .size()
        .reset_index(name="selections")
    )
    save("frequency", freq)
    a = source("explanations")
    save(
        "importance",
        a.assign(magnitude=a.shap.abs())
        .groupby(["feature", "term"], as_index=False)
        .magnitude.mean(),
    )
    save(
        "replay",
        a.groupby("prediction_id")
        .agg(reconstructed=("shap", "sum"), baseline=("base", "first"))
        .eval("reconstructed = reconstructed + baseline")
        .reset_index(),
    )
    figures = {}
    for k, h in json.loads(Path("reports/tables/phase7/experiment.json").read_text())[
        "outputs"
    ].items():
        if k.startswith("reports/figures/phase7/") and k.endswith(".png"):
            if digest(Path(k)) != h:
                raise ValueError("Figure mismatch")
            figures[Path(k).name] = h
            (OUT / Path(k).name).write_bytes(Path(k).read_bytes())
    docs = []
    for title, k in [
        ("Study design", "phase4_protocol"),
        ("Dataset selection", "liver_qc"),
        ("Atlas quality control", "single_cell_qc"),
        ("Model benchmarks", "model_benchmark"),
        ("Independent replication", "external_replication"),
        ("Explaining predictions and biology", "phase7_interpretation"),
        ("Model cards", "phase7_model_cards"),
        ("Reliability", "distribution_shift"),
        ("Calibration", "calibration_analysis"),
        ("Reproducibility", "phase7_design"),
    ]:
        path = Path("reports") / (k + ".md")
        text = re.sub(r"!\[.*?\]\(.*?\)", "", path.read_text())
        text = re.sub(r"\[([^\]]+)\]\((?!https:).*?\)", r"\1", text).replace("—", ",")
        docs.append((k, title, text, digest(path)))
    save(
        "documents", pd.DataFrame(docs, columns=["slug", "title", "content", "sha256"])
    )
    (OUT / "tables.json").write_text(
        json.dumps(
            {"figures": figures, "tables": tables, "atlas": meta["outputs"]}, indent=2
        )
    )


if __name__ == "__main__":
    build()
