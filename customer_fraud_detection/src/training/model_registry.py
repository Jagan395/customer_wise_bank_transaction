"""Where each customer's model, preprocessor, thresholds and scores live. One file per customer and algorithm."""
import importlib, json
import joblib
from ..utils import config as C


def module(algorithm):
    if algorithm not in C.ALGORITHMS: raise ValueError(f"unknown algorithm {algorithm!r}")
    return importlib.import_module(f"src.models.{algorithm}")          # only the requested algorithm is imported


def paths(algorithm, customer):
    p = {"model": C.ARTIFACTS / "customer_models" / algorithm / f"{customer}.joblib", "preprocessor": C.ARTIFACTS / "preprocessors" / algorithm / f"{customer}.joblib",
         "thresholds": C.ARTIFACTS / "thresholds" / algorithm / f"{customer}.json", "scores": C.PROCESSED / "scores" / algorithm / f"{customer}.parquet"}
    for v in p.values(): v.parent.mkdir(parents=True, exist_ok=True)
    return p


def save(algorithm, customer, model, pre, cal):
    p = paths(algorithm, customer); module(algorithm).save(model, p["model"]); joblib.dump(pre, p["preprocessor"], compress=3); p["thresholds"].write_text(json.dumps(cal)); return p


def load(algorithm, customer):
    p = paths(algorithm, customer)
    if not p["model"].exists(): raise FileNotFoundError(f"no {algorithm} model for {customer}")
    return module(algorithm).load(p["model"]), joblib.load(p["preprocessor"]), json.loads(p["thresholds"].read_text())


def selected_algorithm():
    f = C.REPORTS / "selected_algorithm.json"; return json.loads(f.read_text())["algorithm"] if f.exists() else None
