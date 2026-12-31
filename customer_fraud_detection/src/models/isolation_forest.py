"""Isolation Forest, usable on its own: train, score, save, load. Higher score = more unusual."""
import joblib, numpy as np
from sklearn.ensemble import IsolationForest
from ..data.preprocessor import Preprocessor

NAME = "isolation_forest"
DEFAULTS = {"n_estimators": 200, "max_samples": 256, "max_features": 1.0, "bootstrap": False, "contamination": "auto"}
# contamination only moves scikit-learn's own cut-off, not the scores; alerts use thresholds calibrated per customer instead


def make_preprocessor(X): return Preprocessor(scale=False).fit(X)


def train(Z, params=None, seed=42):
    p = {**DEFAULTS, **(params or {})}
    if not isinstance(p["max_samples"], float): p["max_samples"] = min(p["max_samples"], len(Z))
    return IsolationForest(random_state=seed, n_jobs=1, **p).fit(Z)


def score(model, Z): return -model.score_samples(Z)
def save(model, path): joblib.dump(model, path, compress=3)
def load(path): return joblib.load(path)
