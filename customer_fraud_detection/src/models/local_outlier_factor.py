"""Local Outlier Factor in novelty mode, usable on its own. It keeps the training rows, because scoring compares with them."""
import joblib, numpy as np
from sklearn.neighbors import LocalOutlierFactor
from ..data.preprocessor import Preprocessor

NAME = "local_outlier_factor"
DEFAULTS = {"n_neighbors": 30, "metric": "euclidean", "contamination": "auto"}


def make_preprocessor(X): return Preprocessor(scale=True).fit(X)


def train(Z, params=None, seed=42):
    p = {**DEFAULTS, **(params or {})}; p["n_neighbors"] = min(p["n_neighbors"], len(Z) - 1)
    return LocalOutlierFactor(novelty=True, n_jobs=1, **p).fit(Z)      # novelty=True is what allows scoring unseen transactions


def score(model, Z): return np.log(np.maximum(-model.score_samples(Z), 1e-6))
def save(model, path): joblib.dump(model, path, compress=3)
def load(path): return joblib.load(path)
