"""Explain trusted linear pipelines in their fitted feature spaces."""

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator

from spacebio_ai.evaluation.external import cohort, require
from spacebio_ai.experiments.run import partitions
from spacebio_ai.experiments.tracker import digest

T = Path("reports/tables/phase7")
F = Path("reports/figures/phase7")
P = "pathway_balanced"
WARNING = "Research only. Uncalibrated across missions. Contributions describe associations. Do not use for operational decisions."


class Attribution(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    sample_id: str
    mission: str
    feature: str
    artifact: str
    background_n: int
    score: float
    baseline: float
    intercept: float
    shap_values: dict[str, float]
    products: dict[str, float]
    warning: str = WARNING

    @model_validator(mode="after")
    def additive(self):
        require(
            self.products.keys() == self.shap_values.keys() and bool(self.products),
            "Feature mismatch",
        )
        for base, terms in [
            (self.intercept, self.products),
            (self.baseline, self.shap_values),
        ]:
            require(
                math.isclose(
                    base + sum(terms.values()), self.score, abs_tol=1e-9, rel_tol=0
                ),
                "Score mismatch",
            )
        return self


def linear(head, background: np.ndarray, target: np.ndarray):
    import shap

    masker = shap.maskers.Independent(background, max_samples=len(background))
    exp = shap.LinearExplainer(head, masker)(target)
    products = target * head.coef_[0]
    centered = (target - background.mean(0)) * head.coef_[0]
    np.testing.assert_allclose(exp.values, centered, atol=1e-10, rtol=0)
    return exp.values, exp.base_values, products


def integrity() -> dict:
    files = {}
    for n in (4, 5, 6):
        j = json.loads(Path(f"reports/tables/phase{n}/experiment.json").read_text())
        files.update(j.get("outputs", {}))
        files.update(j.get("artifacts", {}))
        files.update(j.get("files", {}))
    for r in pd.read_csv("reports/phase5_resource_usage.csv").itertuples():
        files[r.path] = r.sha256
    for m in [
        "derived",
        "phase4_protocol",
        "phase5_protocol",
        "phase6_protocol",
        "phase7_inputs",
    ]:
        for line in Path(f"reports/{m}.sha256").read_text().splitlines():
            h, p = line.split(maxsplit=1)
            require(files.get(p, h) == h, p)
            files[p] = h
    for path, h in files.items():
        require(digest(Path(path)) == h, path)
    return files


def separate(tr, te):
    require(
        tr.is_unique and te.is_unique and tr.intersection(te).empty,
        "Background overlap",
    )


def explain_all(x, m, files) -> pd.DataFrame:
    ext, _ = cohort()
    saved = pd.read_csv("reports/tables/phase5/predictions.csv")
    s = pd.read_csv("reports/tables/splits.csv")
    records = []
    rows = []
    backgrounds = []
    for analysis in ["primary", "stress", "external"]:
        mode = "stress" if analysis == "external" else analysis
        for fold, tr, te in partitions(m, s, mode):
            prefix = f"{mode}_{fold}"
            data = ext if analysis == "external" else x.loc[te.index]
            mission = "STS-135" if analysis == "external" else te.project.iloc[0]
            separate(tr.index, data.index)
            require(tr.eligible.all(), "Nondevelopment background")
            backgrounds.extend((mission, i) for i in tr.index)
            target = (
                pd.read_csv("reports/external_predictions.csv")
                if analysis == "external"
                else saved[(saved.analysis == mode) & (saved.fold == fold)]
            )
            path = f"artifacts/phase4/{prefix}.joblib"
            require(path in files, "Unverified bundle")
            bundle = joblib.load(path)
            for kind in [P, "stable25", "top25", "panels"]:
                modelpath = (
                    path
                    if kind in ("top25", "panels")
                    else f"artifacts/phase5/{prefix}_{kind}.joblib"
                )
                require(modelpath in files, "Unverified pipeline")
                pipe = (
                    bundle[kind + "_l2"]
                    if modelpath == path
                    else joblib.load(modelpath)
                )
                view, head = pipe
                names = list(view["genes"].names_ if modelpath == path else view.names_)
                bg = view.transform(x.loc[tr.index])
                z = view.transform(data)
                vals, base, raw = linear(head, bg, z)
                expected = (
                    target[target.feature == kind]
                    .set_index("sample_id")
                    .loc[data.index]
                )
                scores = head.decision_function(z)
                np.testing.assert_allclose(
                    head.predict_proba(z)[:, 1],
                    expected.probability,
                    atol=1e-10,
                    rtol=0,
                )
                if analysis == "external":
                    np.testing.assert_allclose(
                        scores, expected.score, atol=1e-10, rtol=0
                    )
                for i, sid in enumerate(data.index):
                    rec = Attribution(
                        sample_id=sid,
                        mission=mission,
                        feature=kind,
                        artifact=modelpath,
                        background_n=len(bg),
                        score=scores[i],
                        baseline=base[i],
                        intercept=head.intercept_[0],
                        shap_values=dict(zip(names, vals[i], strict=True)),
                        products=dict(zip(names, raw[i], strict=True)),
                    )
                    records.append(rec.model_dump_json())
                    for j, name in enumerate(names):
                        rows.append(
                            (
                                mission,
                                sid,
                                kind,
                                name,
                                expected.truth.iloc[i],
                                expected.probability.iloc[i],
                                scores[i],
                                base[i],
                                z[i, j],
                                head.coef_[0, j],
                                raw[i, j],
                                vals[i, j],
                            )
                        )
    (T / "explanations.jsonl").write_text("\n".join(records) + "\n")
    (T / "schema.json").write_text(
        json.dumps(Attribution.model_json_schema(), indent=2) + "\n"
    )
    pd.DataFrame(backgrounds, columns=["mission", "training_id"]).to_csv(
        T / "backgrounds.csv", index=False
    )
    d = pd.DataFrame(
        rows,
        columns=[
            "mission",
            "sample_id",
            "feature",
            "term",
            "truth",
            "probability",
            "score",
            "base",
            "scaled",
            "coefficient",
            "product",
            "shap",
        ],
    )
    d.to_csv(T / "attributions.csv", index=False)
    d.assign(magnitude=d.shap.abs()).groupby(
        ["mission", "feature", "term", "truth"]
    ).agg(
        n=("sample_id", "size"),
        mean=("shap", "mean"),
        mean_abs=("magnitude", "mean"),
        beta=("coefficient", "first"),
        mean_z=("scaled", "mean"),
    ).to_csv(T / "by_arm.csv")
    return d
