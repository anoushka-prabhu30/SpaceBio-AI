"""Frozen standardized feature contributions on log odds."""

import numpy as np
from pydantic import BaseModel


class Explanation(BaseModel):
    sample_id: str
    intercept: float
    coefficients: dict[str, float]
    contributions: dict[str, float]
    warning: str = "Research only. Predictive associations cannot establish causation or reliability on unsupported inputs."


def explain(pipe, x) -> list[Explanation]:
    view, head = pipe
    z = view.transform(x)
    w = head.coef_[0]
    np.testing.assert_allclose(
        (z * w).sum(axis=1) + head.intercept_[0], head.decision_function(z), atol=1e-10
    )
    return [
        Explanation(
            sample_id=i,
            intercept=head.intercept_[0],
            coefficients=dict(zip(view.names_, w, strict=True)),
            contributions=dict(zip(view.names_, row, strict=True)),
        )
        for i, row in zip(x.index, z * w, strict=True)
    ]
