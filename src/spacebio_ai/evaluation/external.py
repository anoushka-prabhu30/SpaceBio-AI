"""Strict STS-135 intake and inference. Never estimate parameters here."""

import csv
import hashlib
import json
import subprocess
import zipfile
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest

from spacebio_ai.experiments.tracker import digest

from .metrics import metrics

T = Path("reports/tables/phase6")
RAW = Path("data/raw/phase6")
C = yaml.safe_load(Path("configs/phase6_experiments.yaml").read_text())


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def verify() -> None:
    require(
        digest(T / "receipt.json")
        == "ff1db4a9df4d7260bfd09ab1c1b7561edc322e88a807d03c9adfda67e57a4338",
        "Receipt mismatch",
    )
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "reports/phase6_protocol.sha256"], check=True
    )
    for name, r in json.loads((T / "receipt.json").read_text()).items():
        require(digest(RAW / name) == r["sha256"], name)


def isa(n: int) -> tuple:
    with zipfile.ZipFile(RAW / f"{n}.zip") as z:
        return tuple(
            pd.read_csv(
                z.open(next(f for f in z.namelist() if token in f)),
                sep="\t",
                index_col="Sample Name",
            )
            for token in [f"s_OSD-{n}.txt", "transcription-profiling"]
        )


def align(x: pd.DataFrame, genes: pd.Index, old: set) -> pd.DataFrame:
    require(
        x.index.is_unique
        and x.columns.is_unique
        and x.columns.sort_values().equals(genes.sort_values()),
        "Incompatible axes",
    )
    x = x.loc[:, genes]
    a = x.to_numpy()
    require(
        np.isfinite(a).all()
        and (a >= 0).all()
        and (a == np.floor(a)).all()
        and (a.sum(axis=1) > 0).all(),
        "Invalid counts",
    )
    hashes = {hashlib.sha256(row.astype("<i8").tobytes()).hexdigest() for row in a}
    require(len(hashes) == len(x) and not hashes & old, "Repeated profile")
    return x


def cohort() -> tuple:
    verify()
    m = pd.read_csv("reports/sample_eligibility.csv")
    genes = pd.read_parquet("data/processed/liver.parquet").index
    s, a = isa(173)
    path = RAW / C["filename"]
    with path.open() as f:
        ids = pd.Index(next(csv.reader(f))[1:])
    require(
        len(ids) == 6
        and ids.is_unique
        and all(ids.sort_values().equals(i.sort_values()) for i in [s.index, a.index]),
        "Sample linkage",
    )
    require(
        a["Parameter Value[Raw Counts Tables]"]
        .str.contains(path.name, regex=False)
        .all(),
        "Assay",
    )
    require("GRCm39.112.gtf" in (RAW / "173.json").read_text(), "Reference")
    expected = {
        "Organism": "Mus musculus",
        "Strain": "C57BL/6NCrl",
        "Age at Launch": 9,
        "Sex": "Female",
        "Material Type": "Liver",
    }
    for k, v in {
        **{f"Characteristics[{k}]": v for k, v in expected.items()},
        "Unit": "week",
        "Comment[Initiation Date]": "08-Jul-2011",
        "Comment[Completion Date]": "21-Jul-2011",
    }.items():
        require(s[k].eq(v).all(), k)
    d = pd.DataFrame(
        {
            "source": s["Source Name"],
            "condition": s["Factor Value[Spaceflight]"],
            "habitat": s["Parameter Value[Habitat]"],
            "platform": a["Parameter Value[sequencing instrument]"],
        }
    )
    e = d[d.source.isin(C["sources"])]
    require(
        d.source.is_unique
        and not d.source.isin(m.animal_id).any()
        and e.set_index("source").condition.to_dict() == C["sources"]
        and e.habitat.eq("AEM").all()
        and d.drop(e.index).condition.eq("Vivarium Control").all()
        and s.loc[d.condition == "Space Flight", "Characteristics[Launch Mission]"]
        .eq("STS-135")
        .all(),
        "Sources",
    )
    x = pd.read_csv(path, index_col=0)
    require(
        x.index.is_unique
        and len(genes) == 57186
        and genes.str.fullmatch("ENSMUSG[0-9]+").all(),
        "Identifiers",
    )
    x = align(
        x.loc[~x.index.str.fullmatch("ERCC-[0-9]+")].T, genes, set(m.profile_hash)
    )
    d.assign(
        reads=x.sum(axis=1),
        detected=x.gt(0).sum(axis=1),
        included=d.index.isin(e.index),
    ).to_csv(T / "sources.csv")
    return x.loc[e.index], e


def infer(x: pd.DataFrame) -> pd.DataFrame:
    verify()
    models = {k: joblib.load(p) for k, p in C["artifacts"].items()}
    bundle = models.pop("phase4")
    models.update({k: bundle[v] for k, v in C["phase4_keys"].items()})
    out = []
    for name, pipe in models.items():
        data = np.zeros((len(x), 1)) if name == "prior" else x
        p = pipe.predict_proba(data)[:, 1]
        score = p if name == "prior" else pipe.decision_function(data)
        out.append(
            pd.DataFrame(
                {
                    "sample_id": x.index,
                    "feature": name,
                    "score": score,
                    "probability": p,
                    "predicted": (p > C["threshold"]).astype(int),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def replicate() -> None:
    x, e = cohort()
    pred = infer(x).join(e, on="sample_id")
    pred["truth"] = pred.condition.eq("Space Flight").astype(int)
    pred.to_csv("reports/external_predictions.csv", index=False)
    results = []
    allocations = []
    for name, g in pred.groupby("feature"):
        r = metrics(g)
        for arm, key in [("ground", "tn"), ("flight", "tp")]:
            r[arm + "_low"], r[arm + "_high"] = binomtest(int(r[key]), 2).proportion_ci(
                method="exact"
            )
        b = [metrics(g.drop(i))["balanced_accuracy"] for i in g.index]
        results.append(dict(feature=name, **r, omit_min=min(b), omit_max=max(b)))
        for pair in combinations(g.sample_id, 2):
            allocations.append(
                dict(
                    feature=name,
                    flight="|".join(pair),
                    **metrics(g.assign(truth=g.sample_id.isin(pair).astype(int))),
                )
            )
    pd.DataFrame(results).to_csv("reports/external_metrics.csv", index=False)
    pd.DataFrame(allocations).to_csv(T / "allocations.csv", index=False)


if __name__ == "__main__":
    replicate()
