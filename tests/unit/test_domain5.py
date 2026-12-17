"""Synthetic fixtures. No model hub downloads or remote code."""

import joblib
import numpy as np
import pandas as pd
import pytest

from spacebio_ai.embeddings import load, store, validate_frame
from spacebio_ai.embeddings.pilot import choose
from spacebio_ai.features.domain import DomainView, membership, weights


def test_unique_genes():
    ann = pd.DataFrame({"symbol": ["A", "A", "B", None]}, index=list("abcd"))
    sets = pd.DataFrame({"pathway": ["p"] * 3, "symbol": ["A", "B", "C"]})
    assert membership(ann, sets, 1) == {"p": ["c"]}
    assert not membership(ann, sets, 2)
    with pytest.raises(ValueError):
        DomainView("pathway_z", {"a": ["missing"]}).fit(
            pd.DataFrame({"gene": [1, 2]}), np.array([0, 1])
        )


def test_cache(tmp_path):
    x = pd.DataFrame({"x": [1.0, 2.0], "z": [3.0, 4.0]}, index=["a", "b"])
    p = tmp_path / "small.parquet"
    store(x, p, "revision")
    pd.testing.assert_frame_equal(load(p, "revision", x.index, 2), x)
    with pytest.raises(ValueError):
        validate_frame(x, x.index[::-1], 2)
    with pytest.raises(ValueError):
        load(p, "revision", x.index, 4)
    with pytest.raises(ValueError):
        load(p, "other", x.index, 2)
    p.write_bytes(b"changed")
    with pytest.raises(ValueError):
        load(p, "revision", x.index, 2)


def test_balance():
    x = pd.DataFrame({"keep": [True] * 8, "sample_id": ["a"] * 4 + ["b"] * 4})
    pd.testing.assert_frame_equal(choose(x, 2, 42), choose(x.iloc[::-1], 2, 42))
    w = weights(np.array(["a", "b", "b"]))
    assert w[0] == w[1] + w[2] and w.mean() == 1


@pytest.mark.parametrize(
    "kind",
    [
        "rank25",
        "robust25",
        "balanced25",
        "stable25",
        "pathway_rank",
        "pathway_z",
        "pathway_balanced",
    ],
)
def test_leave_target_alone(kind, tmp_path):
    x = pd.DataFrame(
        np.random.default_rng(42).poisson(10, (18, 100)),
        columns=[str(i) for i in range(100)],
    )
    train = x.iloc[:16]
    y = np.tile([0, 1], 8)
    d = np.repeat(["one", "two"], 8)
    view = DomainView(kind, {"p": ["0", "1", "3"]}).fit(train, y, d)
    a = view.transform(x.iloc[16:])
    x.iloc[-1, :5] = 500
    np.testing.assert_allclose(view.transform(x.iloc[16:])[0], a[0])
    f = tmp_path / "view"
    joblib.dump(view, f)
    np.testing.assert_allclose(joblib.load(f).transform(x.iloc[[16]])[0], a[0])
    with pytest.raises(ValueError):
        view.transform(x.iloc[:, :99])
