"""Outer mission jackknife sensitivity, without external samples."""

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

from spacebio_ai.evaluation.external import C, T, require, verify
from spacebio_ai.experiments.run import partitions
from spacebio_ai.features.domain import DomainView, weights


def deletions(train: pd.DataFrame):
    require(
        train.eligible.all()
        and train.project.nunique() == 2
        and train.subject.notna().all(),
        "Development only",
    )
    for subject in train.subject.unique():
        yield subject, train[train.subject != subject]


def compare(u: pd.Series, v: pd.Series) -> dict:
    a, b = u.align(v, fill_value=0)
    return {
        "jaccard": len(u.index.intersection(v.index)) / len(a),
        "cosine": a.dot(b) / (np.linalg.norm(a) * np.linalg.norm(b)),
        "rank": np.corrcoef(rankdata(abs(a)), rankdata(abs(b)))[0, 1],
    }


def run() -> None:
    verify()
    sets = joblib.load(C["artifacts"][C["primary"]])[0].sets
    m = pd.read_csv("reports/sample_eligibility.csv", index_col="sample_id")
    x = pd.read_parquet("data/processed/liver.parquet").T.loc[m.index[m.eligible]]
    old = pd.read_csv("reports/tables/phase5/predictions.csv").query(
        "analysis=='primary'"
    )
    rows = []
    features = []
    for fold, tr, te in partitions(
        m, pd.read_csv("reports/tables/splits.csv"), "primary"
    ):
        for kind in ["top25", "stable25", C["primary"]]:
            for subject, d in [(None, tr), *deletions(tr)]:
                X = x.loc[d.index]
                y = d.condition.eq("Space Flight").astype(int).to_numpy()
                groups = d.project.to_numpy()
                view = DomainView(kind, sets).fit(X, y, groups)
                head = LogisticRegression(
                    C=0.1, solver="liblinear", max_iter=1000, random_state=42
                ).fit(
                    view.transform(X),
                    y,
                    sample_weight=weights(groups) if kind == C["primary"] else None,
                )
                z = view.transform(x.loc[te.index])
                p = head.predict_proba(z)[:, 1]
                beta = pd.Series(head.coef_[0], index=view.names_)
                impact = pd.Series(abs(z * head.coef_).mean(0), index=view.names_)
                key = {
                    "mission": te.project.iloc[0],
                    "feature": kind,
                    "removed": subject,
                }
                features.extend(
                    dict(**key, name=k, beta=v, impact=impact[k])
                    for k, v in beta.items()
                )
                if subject is None:
                    np.testing.assert_allclose(
                        p,
                        old[(old.fold == fold) & (old.feature == kind)]
                        .set_index("sample_id")
                        .loc[te.index, "probability"],
                        atol=1e-7,
                    )
                    base, b0, i0 = p, beta, impact
                else:
                    rows.append(
                        dict(
                            **key,
                            **compare(b0, beta),
                            impact_rank=compare(i0, impact)["rank"],
                            mean_change=abs(p - base).mean(),
                            maximum=abs(p - base).max(),
                            switches=((p > 0.5) != (base > 0.5)).sum(),
                            n=len(te),
                        )
                    )
    pd.DataFrame(rows).to_csv(T / "deletion.csv", index=False)
    pd.DataFrame(features).to_csv(T / "coefficients.csv", index=False)


if __name__ == "__main__":
    run()
