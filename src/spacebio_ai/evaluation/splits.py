from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

from spacebio_ai.preprocessing import registry, tables


def check(train: pd.DataFrame, test: pd.DataFrame, mission: bool) -> None:
    if set(train.index) & set(test.index):
        raise ValueError("Repeated sample")
    for part in [train, test]:
        if (
            not part.index.is_unique
            or set(part.condition) != {"Ground Control", "Space Flight"}
            or part.subject.isna().any()
        ):
            raise ValueError("Invalid classes or subjects")
    for key in ["subject", "profile_hash"] + (
        ["project", "accession"] if mission else []
    ):
        if key in train and set(train[key]) & set(test[key]):
            raise ValueError("Overlap: " + key)


def build(m: pd.DataFrame, atlas: pd.DataFrame) -> pd.DataFrame:
    cfg = yaml.safe_load(Path("configs/evaluation.yaml").read_text())
    dev = m[m.eligible]
    if set(dev.project) != set(cfg["missions"]):
        raise ValueError("Development missions changed")
    items = []

    def add(name, train, test, mission=False):
        check(train, test, mission)
        for role, part in [("train", train), ("test", test)]:
            items.append(
                part[["subject", "project", "condition", "accession"]].assign(
                    fold=name, role=role
                )
            )

    for project in cfg["missions"]:
        add(
            "mission_" + project,
            dev[dev.project != project],
            dev[dev.project == project],
            True,
        )
    add("stress_only", dev, m[(m.project == cfg["stress"]) & m.flight_ground], True)
    splitter = StratifiedGroupKFold(
        n_splits=cfg["folds"], shuffle=True, random_state=cfg["seed"]
    )
    for i, (a, b) in enumerate(splitter.split(dev, dev.condition, dev.subject)):
        add(f"subject_{i}", dev.iloc[a], dev.iloc[b])
    atlas = atlas.assign(subject=atlas.animal_id)
    pairs = (
        atlas.drop_duplicates("subject")
        .sort_values(["age", "subject"])
        .groupby("condition")
        .subject.apply(list)
    )
    for i, pair in enumerate(zip(*pairs, strict=True)):
        for tissue in atlas.accession.unique():
            held = atlas.subject.isin(pair)
            add(
                f"atlas_{i}_{tissue}",
                atlas[~held & (atlas.accession != tissue)],
                atlas[held & (atlas.accession == tissue)],
            )
    return pd.concat(items)


def run() -> None:
    m = pd.read_csv("reports/sample_eligibility.csv", index_col=0)
    result = build(m, registry().query("barcodes.notna()"))
    result.to_csv(tables / "splits.csv")
    result.groupby(["fold", "role", "condition"]).subject.nunique().unstack().to_csv(
        tables / "fold_counts.csv"
    )
