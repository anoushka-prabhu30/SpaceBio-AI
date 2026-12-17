"""Fixed CPU estimators from the locked protocol."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier


def estimator(name: str, params: dict, seed: int):
    factory = {
        "prior": DummyClassifier,
        "l2": LogisticRegression,
        "elastic": SGDClassifier,
        "svm": LinearSVC,
        "forest": RandomForestClassifier,
        "xgb": XGBClassifier,
    }
    return factory[name](random_state=seed, **params)
