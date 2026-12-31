"""One-Class SVM, usable on its own. Training cost grows roughly with the square of the rows, so very long histories use the latest rows."""
import joblib, numpy as np
from sklearn.svm import OneClassSVM
from ..data.preprocessor import Preprocessor

NAME = "one_class_svm"
DEFAULTS = {"kernel": "rbf", "nu": 0.05, "gamma": "scale"}
MAX_ROWS = 4000


def make_preprocessor(X): return Preprocessor(scale=True).fit(X)
def train(Z, params=None, seed=42): return OneClassSVM(cache_size=200, **{**DEFAULTS, **(params or {})}).fit(Z[-MAX_ROWS:])
def score(model, Z): return -model.decision_function(Z)
def save(model, path): joblib.dump(model, path, compress=3)
def load(path): return joblib.load(path)
