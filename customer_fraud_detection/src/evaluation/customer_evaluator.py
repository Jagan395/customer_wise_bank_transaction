"""Collects the four per-algorithm training reports and turns them into comparable measures."""
import numpy as np, pandas as pd
from ..utils import config as C

HIGHER = ("stress_detection", "context_separation", "score_stability", "alert_consistency")       # the rest: lower is better


def load_results():
    f = {a: C.REPORTS / f"training_{a}.csv" for a in C.ALGORITHMS}; missing = [a for a, p in f.items() if not p.exists()]
    if missing: raise FileNotFoundError("train these first: " + ", ".join(missing))
    d = pd.concat([pd.read_csv(p) for p in f.values()], ignore_index=True); return d


def measures(d):
    err = lambda r, t: np.log2((r + .005) / (t + .005)).abs()
    return pd.DataFrame({"customer_file": d.customer_file, "algorithm": d.algorithm, "stress_detection": d.suspicious_flagged, "context_separation": d.context_separation,
                         "alert_rate_control": err(d.test_rate_moderate, C.ALERT_RATES["MODERATE"]), "score_stability": d.score_stability, "alert_consistency": d.alert_consistency,
                         "threshold_robustness": d.threshold_sensitivity, "latency": d.inference_ms_one, "training_time": d.train_seconds, "model_size": d.model_mb})
