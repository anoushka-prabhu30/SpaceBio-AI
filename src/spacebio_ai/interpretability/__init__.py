import numpy as np
import pandas as pd


def coefficients(model, names, info: dict, symbols: dict) -> pd.DataFrame:
    weights = model.coef_[0]
    idx = np.argsort(-np.abs(weights), kind="stable")[:250]
    return pd.DataFrame(
        {
            **info,
            "feature_id": names[idx],
            "symbol": [symbols.get(names[i], "") for i in idx],
            "weight": weights[idx],
            "rank": np.arange(len(idx)) + 1,
            "selection_order": idx + 1,
        }
    )
