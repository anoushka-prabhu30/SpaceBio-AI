"""Build versioned Parquet catalogs from preserved research outputs."""

import argparse
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from spacebio_ai.experiments.tracker import digest

R = Path("reports")
T = R / "tables"
D = Path("data/processed")
GENES = [
    "C3",
    "C4b",
    "Cfb",
    "Cd19",
    "Gapdh",
    "Met",
    "Cox5a",
    "Hbb-bs",
    "Actb",
    "Myh6",
    "Tnnt2",
    "Ifit1",
    "Tlr4",
    "Cyp3a11",
    "B2m",
    "Pecam1",
    "Lyz2",
    "Ptprc",
    "Ttn",
    "Myh4",
    "Rplp0",
    "Vps28",
    "Clcn7",
]


def root(mode):
    if mode not in ("full", "portfolio"):
        raise ValueError("Unknown mode")
    return Path(os.getenv("SPACEBIO_ARTIFACTS", "artifacts/application")) / mode


def read(k):
    import pandas as pd

    return pd.read_csv(R / (k + ".csv"))


def samples():
    import numpy as np
    import pandas as pd

    liver = read("sample_eligibility")
    liver["role"] = np.select(
        [liver.eligible, liver.reason.str.startswith("stress")],
        ["Development", "Stress"],
        default="Excluded",
    )
    atlas = (
        read("pilot_registry")
        .query("tissue!='Liver'")
        .assign(project="RR-8", role="Atlas", reason="Paired exploratory tissues")
    )
    ext = (
        read("tables/phase6/sources")
        .rename(
            columns={
                "Sample Name": "sample_id",
                "source": "animal_id",
                "platform": "instrument",
            }
        )
        .assign(
            project="STS-135",
            accession="OSD-173",
            modality="bulk RNA sequencing",
            tissue="Liver",
            title="STS-135 mouse liver transcriptomics",
            age=9,
            age_unit="week",
            sex="Female",
            strain="C57BL/6NCrl",
            role=lambda d: np.where(d.included, "Replication", "Excluded"),
            reason=lambda d: np.where(d.included, "Flight vs AEM", "Vivarium control"),
        )
    )
    s = pd.concat([liver, atlas, ext], ignore_index=True).rename(
        columns={"project": "study"}
    )
    s["source"] = (
        "https://visualization.osdr.nasa.gov/biodata/api/v2/dataset/"
        + s.accession
        + "/"
    )
    s["sensitivity"] = s.sensitivity_eligible.eq(True)
    s["age"] = s.age.astype("string") + " " + s.age_unit
    s = s.rename(columns={"study": "mission_id"})
    s = s[
        [
            "sample_id",
            "accession",
            "mission_id",
            "role",
            "tissue",
            "condition",
            "modality",
            "animal_id",
            "age",
            "sex",
            "strain",
            "technical_batch",
            "instrument",
            "days",
            "sensitivity",
            "reason",
            "source",
            "title",
            "publication",
        ]
    ]
    s["days"] = s.days.astype("string")
    summary = (
        s.assign(
            flight=s.condition.eq("Space Flight"),
            ground=s.condition.eq("Ground Control"),
            included=s.role.ne("Excluded"),
        )
        .groupby("accession", as_index=False)
        .agg(
            mission_id=("mission_id", "first"),
            title=("title", "first"),
            samples=("sample_id", "size"),
            sources=("animal_id", "nunique"),
            tissue=("tissue", "first"),
            modality=("modality", "first"),
            flight=("flight", "sum"),
            ground=("ground", "sum"),
            included=("included", "sum"),
            source=("source", "first"),
        )
    )
    return s, summary


def atlas():
    import anndata as ad
    import numpy as np
    import pandas as pd

    z = pd.read_parquet(T / "embedding_combined.parquet")
    a = ad.read_h5ad(D / "atlas.h5ad", backed="r")
    import h5py
    from scipy.sparse import csr_matrix

    ids = np.array([np.flatnonzero(a.var.symbol == g).item() for g in GENES])
    blocks = []
    with h5py.File(D / "atlas.h5ad", "r") as f:
        mat = f["X"]
        if mat.attrs["encoding-type"] != "csr_matrix":
            raise ValueError("Expected CSR atlas")
        offsets = mat["indptr"][:]
        for i in range(0, a.n_obs, 1024):
            ptr = offsets[i : i + 1025]
            span = slice(ptr[0], ptr[-1])
            block = csr_matrix(
                (mat["data"][span], mat["indices"][span], ptr - ptr[0]),
                shape=(len(ptr) - 1, a.n_vars),
            )
            blocks.append(block[:, ids].toarray())
    values = pd.DataFrame(np.vstack(blocks), index=a.obs_names, columns=GENES)
    a.file.close()
    z = z.join(values, validate="one_to_one").drop(columns="cluster")
    if z.isna().any().any():
        raise ValueError("Missing barcode")
    z = z.sample(frac=1, random_state=42)
    z["rank_n"] = z.groupby("sample_id").cumcount()
    z = z.sort_values(["rank_n", "sample_id"]).reset_index(drop=True)
    pb = pd.read_parquet(D / "pseudobulk.parquet")
    symbols = pd.read_csv(T / "atlas_features.csv").set_index("id").symbol
    pb = np.log1p(pb.div(pb.sum()) * 1e6).assign(symbol=symbols).reset_index()
    return z, pb


def records(files):
    import numpy as np
    import pandas as pd

    from spacebio_ai.registry.records import registry, runs

    exp = runs()
    models, registry_rows = registry(files, exp)
    a = read("tables/phase7/attributions")
    ids = ["feature", "sample_id", "mission"]
    p = a.drop_duplicates(ids).merge(
        registry_rows, on=ids, validate="one_to_one", suffixes=("", "_saved")
    )
    if not np.allclose(p.score, p.score_saved, rtol=0, atol=1e-10):
        raise ValueError("Frozen score mismatch")
    p["prediction_id"] = p.feature + "__" + p.sample_id
    p["analysis"] = np.select(
        [p.mission == "STS-135", p.mission == "RR-9"],
        ["external", "stress"],
        default="primary",
    )
    p["predicted"] = (p.probability > 0.5).astype(int)
    p["model"] = "l2"
    p = p[
        [
            "prediction_id",
            "mission",
            "feature",
            "analysis",
            "sample_id",
            "truth",
            "predicted",
            "probability",
            "score",
            "base",
            "intercept",
            "training_n",
            "version",
        ]
    ]
    a = a.merge(p[ids + ["prediction_id"]], on=ids, validate="many_to_one")
    perf = []
    scores = []
    folds = []
    for b, f, h in [
        ("model_leaderboard", "out_of_fold_predictions", "fold_metrics"),
        ("phase5_model_comparison", "tables/phase5/predictions", "tables/phase5/folds"),
    ]:
        perf.append(read(b))
        scores.append(read(f))
        folds.append(read(h))
    ext = read("external_predictions").assign(
        analysis="external", mission="STS-135", fold="STS-135"
    )
    ext["model"] = np.where(ext.feature == "prior", "prior", "l2")
    scores.append(ext)
    em = read("external_metrics").assign(analysis="external", average="pooled")
    em["model"] = np.where(em.feature == "prior", "prior", "l2")
    perf.append(em)
    metrics = pd.concat(perf).drop_duplicates(
        ["analysis", "feature", "model", "average"]
    )
    sc = pd.concat(scores).drop_duplicates(
        ["analysis", "feature", "model", "sample_id"]
    )
    checked = p.merge(
        sc.query("model=='l2'"),
        on=["analysis", "feature", "sample_id"],
        validate="one_to_one",
        suffixes=("", "_old"),
    )
    if (
        len(checked) != 280
        or not np.allclose(
            checked.probability, checked.probability_old, atol=1e-10, rtol=0
        )
        or not checked.truth.eq(checked.truth_old).all()
    ):
        raise ValueError("Prediction consistency")
    reg = registry_rows.drop(
        columns=["sample_id", "base", "intercept", "score"]
    ).drop_duplicates()
    return {
        "experiments": exp,
        "models": models,
        "registry": reg,
        "predictions": p,
        "explanations": a,
        "metrics": metrics[perf[0].columns],
        "folds": pd.concat(folds).drop_duplicates(
            ["analysis", "feature", "model", "fold"]
        )[folds[1].columns],
        "scores": sc[
            [
                "analysis",
                "feature",
                "model",
                "sample_id",
                "mission",
                "truth",
                "predicted",
                "probability",
                "score",
                "fold",
            ]
        ],
    }


def build():
    import pandas as pd

    from spacebio_ai.interpretability.frozen import integrity

    files = integrity()
    manifest = json.loads((T / "phase7/experiment.json").read_text())
    for path, h in manifest["outputs"].items():
        if path.startswith("reports/") and digest(Path(path)) != h:
            raise ValueError(path)
    tables = records(files)
    s, studies = samples()
    z, pb = atlas()
    tables.update(
        samples=s,
        datasets=studies,
        missions=s.groupby("mission_id", as_index=False).agg(
            samples=("sample_id", "size"), sources=("animal_id", "nunique")
        ),
        qc=read("qc_summary"),
    )
    for k in [
        "annotations",
        "enrichment",
        "by_arm",
        "contrasts",
        "profiles",
        "overlap",
        "gene_importance",
        "model_genes",
    ]:
        tables[k] = read("tables/phase7/" + k)
    for k in ["distances", "calibration", "risk", "alarms", "deletion"]:
        tables[k] = read("tables/phase6/" + k)
    tables["pathways"] = (
        tables["annotations"]
        .groupby(["pathway", "name", "source"], as_index=False)
        .agg(genes=("gene_id", "nunique"))
    )
    tables["tissues"] = (
        tables["qc"].groupby("tissue", as_index=False)[["before", "after"]].sum()
    )
    tables["stability"] = read("tables/phase5/stability")
    sources = [
        *T.glob("phase[4567]/experiment.json"),
        *R.glob("*.csv"),
        *T.glob("phase[4567]/*.csv"),
        R / "phase7_model_cards.md",
        T / "phase7/explanations.jsonl",
        T / "embedding_combined.parquet",
        T / "atlas_features.csv",
        D / "atlas.h5ad",
        D / "pseudobulk.parquet",
    ]
    hashes = {str(p): digest(p) for p in sources}
    tables["provenance"] = pd.DataFrame(
        [
            {"record": p.name, "sha256": hashes[str(p)], "group": p.parent.name}
            for p in sources
        ]
    )
    for mode in ["portfolio", "full"]:
        out = root(mode)
        out.mkdir(parents=True, exist_ok=True)
        light = mode == "portfolio"
        tables["embedding"] = z[z.rank_n < 180] if light else z
        tables["expression"] = pb[pb.symbol.isin(GENES)] if light else pb
        tables["atlas_genes"] = pd.DataFrame({"symbol": GENES})
        meta = {
            "schema": "1.0",
            "mode": mode,
            "created": datetime.now(UTC).isoformat(),
            "revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "sources": hashes,
            "tables": {},
        }
        for k, d in tables.items():
            path = out / (k + ".parquet")
            d.to_parquet(path, index=False, compression="zstd")
            meta["tables"][k] = {
                "sha256": digest(path),
                "rows": len(d),
                "columns": list(d.columns),
            }
        (out / "manifest.json").write_text(json.dumps(meta, indent=2))
        print(
            mode,
            len(tables),
            "tables",
            sum(p.stat().st_size for p in out.iterdir()),
            "bytes",
        )


def verify(mode):
    out = root(mode)
    meta = json.loads((out / "manifest.json").read_text())
    if meta["mode"] != mode or meta["schema"] != "1.0":
        raise ValueError("Version mismatch")
    for k, v in meta["tables"].items():
        if not k.isidentifier() or digest(out / (k + ".parquet")) != v["sha256"]:
            raise ValueError("Catalog integrity check failed")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "verify"])
    if parser.parse_args().action == "build":
        build()
    for mode in ["portfolio", "full"]:
        verify(mode)
