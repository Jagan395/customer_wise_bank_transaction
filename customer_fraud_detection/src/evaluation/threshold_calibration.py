"""Turns one model's raw scores into thresholds for one customer, using that customer's VALIDATION scores.
Scores of different algorithms have different units, so all reporting uses the calibrated tail probability instead."""
import numpy as np
from ..utils import config as C


def fit_tail(v, start=0.90):
    """Smooth tail above the 90th percentile (generalised Pareto by moments), so rare levels do not hang on one or two rows.
    A negative shape means the scores have an upper limit, as with a saturating One-Class SVM; it is allowed so the threshold stays reachable."""
    v = np.sort(np.asarray(v, float)); u = float(np.quantile(v, start)); e = v[v > u] - u
    if len(e) < 8 or e.std() < 1e-12: return {"u": u, "start": start, "shape": 0.0, "scale": max(float(e.mean()) if len(e) else 1e-6, 1e-6)}
    m, s2 = e.mean(), e.var(); xi = float(np.clip(.5 * (1 - m * m / s2), -1.0, .4)); return {"u": u, "start": start, "shape": xi, "scale": float(max(m * (1 - xi), 1e-9))}


def tail_threshold(t, rate):
    q = rate / (1 - t["start"]); return t["u"] + (t["scale"] * ((q ** -t["shape"] - 1) / t["shape"]) if abs(t["shape"]) > 1e-6 else -t["scale"] * np.log(q))


def tail_probability(cal, s):
    """Estimated share of this customer's normal transactions scoring at least s. Not a fraud probability."""
    s = np.asarray(s, float); t = cal["tail"]; g = np.asarray(cal["grid"]); body = 1 - np.interp(s, g, np.linspace(0, t["start"], len(g))); x = np.maximum(s - t["u"], 0) / t["scale"]; xi = t["shape"]
    tail = (1 - t["start"]) * (np.maximum(1 + xi * x, 1e-12) ** (-1 / xi) if abs(xi) > 1e-6 else np.exp(-x)); return np.where(s > t["u"], np.maximum(tail, 1e-6), body)


METHODS = {
    "validation_tail_fit": lambda tr, va, r: tail_threshold(fit_tail(va), r),
    "validation_quantile": lambda tr, va, r: float(np.quantile(va, 1 - r)),
    "training_quantile": lambda tr, va, r: float(np.quantile(tr, 1 - r)),
    "median_plus_mad": lambda tr, va, r: float(np.median(va) + __import__("scipy.stats", fromlist=["norm"]).norm.isf(r) * 1.4826 * np.median(np.abs(va - np.median(va))))}


def calibrate(train_scores, val_scores, rates=None, method="validation_tail_fit"):
    rates = rates or C.ALERT_RATES; t = fit_tail(val_scores)
    return {"method": method, "rates": rates, "levels": {k: float(METHODS[method](train_scores, val_scores, r)) for k, r in rates.items()}, "tail": t,
            "grid": np.quantile(val_scores, np.linspace(0, t["start"], 41)).tolist(), "validation_rows": len(val_scores)}


def level(cal, s):
    s = np.asarray(s, float); L = cal["levels"]; return np.select([s >= L["EXTREME"], s >= L["HIGH"], s >= L["MODERATE"]], ["EXTREME", "HIGH", "MODERATE"], "NORMAL")
