"""Synthetic fixtures for QC, alignment and leakage safeguards."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from spacebio_ai.evaluation.splits import check
from spacebio_ai.features import pipeline
from spacebio_ai.preprocessing.atlas import aggregate, fence


def test_sparse_sums():
    x = sparse.csr_matrix([[1, 0], [2, 3], [4, 5]])
    np.testing.assert_array_equal(aggregate(x, np.array([True, False, True])), [5, 5])
    assert sparse.issparse(x) and x.nnz == 5
    with pytest.raises(ValueError):
        aggregate(x, np.zeros(3, bool))
    assert fence(np.arange(20), 1) > 19


def test_transform_isolation():
    x = pd.DataFrame({"one": [1, 3, 4, 1], "two": [1, 1, 3, 5]})
    model = pipeline().fit(x.iloc[:3])
    mu = model["scale"].mean_.copy()
    model.transform(x.iloc[3:])
    np.testing.assert_array_equal(mu, model["scale"].mean_)
    for bad in [x.iloc[:, ::-1], x.assign(one=np.nan), x.assign(two=-1), x * 0]:
        with pytest.raises(ValueError):
            model.transform(bad)
    assert pipeline({"test": ["one", "two"]}).fit_transform(x).shape == (4, 1)


@pytest.mark.parametrize("key", ["subject", "profile_hash", "project", "accession"])
def test_reject_leakage(key):
    a = pd.DataFrame(
        {
            "subject": ["a", "b"],
            "profile_hash": ["h1", "h2"],
            "project": ["x", "x"],
            "accession": ["1", "1"],
            "condition": ["Space Flight", "Ground Control"],
        }
    )
    b = a.copy()
    b.index = [2, 3]
    for k in ["subject", "profile_hash", "project", "accession"]:
        b[k] = b[k] + "!"
    check(a, b, True)
    b[key] = a[key].to_numpy()
    with pytest.raises(ValueError, match="Overlap"):
        check(a, b, True)
