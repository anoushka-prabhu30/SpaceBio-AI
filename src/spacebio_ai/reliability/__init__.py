"""Descriptive distance from training center, no decision rule."""

import numpy as np


def displacement(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, float]:
    center = train.mean(0)
    return np.abs(test - center).mean(1), float(np.abs(train - center).mean(1).mean())
