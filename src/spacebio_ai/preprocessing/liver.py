"""Align by stable gene ID and audit specimen handling from NASA ISA records."""

import hashlib
import zipfile
from pathlib import Path

import pandas as pd

from . import out, raw, registry, tables


def isa(url: str, acc: str) -> pd.DataFrame:
    archive = Path(".cache/audit") / hashlib.sha256(("GET" + url).encode()).hexdigest()
    if not archive.exists():
        client_table = pd.read_csv(tables / "isa_fields.csv", index_col=0)
        return client_table[client_table.accession == acc].drop(columns="accession")
    with zipfile.ZipFile(archive) as z:
        (name,) = [n for n in z.namelist() if "transcription-profiling" in n]
        study = pd.read_csv(z.open(f"s_{acc}.txt"), sep="\t", index_col="Sample Name")
        assay = pd.read_csv(z.open(name), sep="\t", index_col="Sample Name")
    df = assay.join(study, rsuffix="_study")
    fields = {
        "[habitat]": "habitat",
        "[duration]": "days",
        "[euthanasia location]": "location",
        "[dissection condition]": "dissection",
        "[sample preservation method]": "preservation",
        "[sequencing instrument]": "instrument",
        "[treatment]": "treatment",
        "[euthanasia date]": "collection_date",
        "biospecimen subject id]": "group_id",
        "[exposure duration]": "exposure_duration",
    }
    return pd.DataFrame(
        {v: df[c] for k, v in fields.items() for c in df if c.lower().endswith(k)}
    )


def run() -> None:
    m = registry().query("tissue=='Liver'").copy()
    sources = []
    meta = []
    blocks = []
    coverage = {}
    for acc, g in m.groupby("accession"):
        df = pd.read_csv(raw / g.matrix.iloc[0], index_col=0)
        if not df.index.is_unique or set(df.columns) != set(g.index):
            raise ValueError(acc)
        coverage[acc] = df.index
        spike = df.index.str.startswith("ERCC-")
        if (
            spike.sum() not in [0, 92]
            or not df.index[~spike].str.fullmatch(r"ENSMUSG\d{11}").all()
        ):
            raise ValueError(acc)
        block = df.loc[~spike, g.index]
        blocks.append(block)
        info = isa(g.source_url.iloc[0], acc)
        sources.append(info.assign(accession=acc))
        g = g.join(info, validate="1:1")
        if g.instrument.isna().any():
            raise ValueError("Missing assay links")
        g["reads"] = block.sum()
        g["detected"] = (block > 0).sum()
        g["ercc_reads"] = df.loc[spike].sum() if spike.any() else pd.NA
        meta.append(g)
    pd.concat(sources).to_csv(tables / "isa_fields.csv")
    m = pd.concat(meta)
    m["subject"] = m.project + "|" + m.animal_id
    m["age_label"] = m.age.astype(str) + " " + m.age_unit
    m.loc[m.project == "RR-9", "days"] = 33
    m.loc[m.project == "RR-9", "days_source"] = "study duration for matched arms only"
    m.loc[(m.project == "RR-9") & ~m.flight_ground, "days"] = pd.NA
    m["eligible"] = m.flight_ground & (m.project != "RR-9")
    m["reason"] = "included: within-mission flight or designated ground"
    m.loc[~m.flight_ground, "reason"] = (
        "excluded: "
        + m.loc[~m.flight_ground, "condition"]
        + " is outside designated contrast"
    )
    m.loc[m.flight_ground & (m.project == "RR-9"), "reason"] = (
        "stress only: 2017 flight vs rescheduled 2018 ground"
    )
    common = pd.concat(blocks, axis=1, join="inner")
    if (
        common.shape != (57186, 109)
        or common.T.duplicated().any()
        or m.subject.duplicated().any()
        or (m.reads <= 0).any()
    ):
        raise ValueError("Check subjects, counts or identifiers")
    m["profile_hash"] = [
        hashlib.sha256(common[s].to_numpy(dtype="<i8").tobytes()).hexdigest()
        for s in m.index
    ]
    m["instrument_review"] = m.instrument.str.contains(r"NovaSeq 600[1-6]$")
    m["sensitivity_eligible"] = m.eligible & ~m.instrument_review
    m.to_csv("reports/sample_eligibility.csv")
    common.to_parquet(out / "liver.parquet")
    union = sorted(set().union(*coverage.values()))
    mapping = pd.DataFrame(
        {k: pd.Index(union).isin(v) for k, v in coverage.items()},
        index=pd.Index(union, name="gene_id"),
    )
    mapping["shared"] = mapping.all(axis=1)
    mapping["namespace"] = [
        "ERCC" if k.startswith("ERCC") else "Ensembl mouse" for k in union
    ]
    source = Path(".cache/annotation.tsv")
    if source.exists():
        ann = pd.read_csv(
            source,
            sep="\t",
            names=["gene_id", "symbol", "biotype"],
            index_col=0,
            keep_default_na=False,
        )
        ann = ann[~ann.index.duplicated(keep=False)]
    else:
        ann = pd.read_csv("reports/gene_mapping.csv", index_col=0)[
            ["symbol", "biotype"]
        ]
    mapping.join(ann, validate="1:1").to_csv("reports/gene_mapping.csv")
    counts = []
    for field in [
        "project",
        "age_label",
        "sex",
        "strain",
        "days",
        "location",
        "dissection",
        "instrument",
        "technical_batch",
        "habitat",
        "preservation",
        "control_type",
        "treatment",
        "collection_date",
    ]:
        for (project, value, condition), n in (
            m[m.flight_ground]
            .groupby(
                ["project", field, "condition"]
                if field != "project"
                else ["project", "mission", "condition"],
                dropna=False,
            )
            .size()
            .items()
        ):
            counts.append((project, field, value, condition, n))
    pd.DataFrame(
        counts, columns=["project", "variable", "level", "condition", "n"]
    ).to_csv(tables / "confounding.csv", index=False)
