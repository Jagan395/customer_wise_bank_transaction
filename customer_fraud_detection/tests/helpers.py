import numpy as np
from src.features.behavioural_features import CustomerState, FEATURES, Txn
DAY = 86400


def history(n=700, seed=0):
    """A small made-up customer: daytime UPI payments around Rs 200 to 20 known shops, from day 20000."""
    r = np.random.default_rng(seed); ts = 20000 * DAY + np.cumsum(r.exponential(9 * 3600, n)); ts = ts - ts % DAY + r.uniform(9, 21, n) * 3600; ts.sort(); bal = 50000.0; out = []
    for i in range(n): a = round(float(10 ** r.normal(2.3, .35)), 2); bal = max(bal - a, 100) + 210; out.append(Txn(float(ts[i]), a, "DEBIT", "UPI", f"shop{r.integers(20)}", "merchant", "5411", "A1", False, bal, f"T{i}"))
    return out


def matrix(txns, state=None):
    s = state or CustomerState("x"); F = []
    for t in txns: f = s.features(t); F.append([f[k] for k in FEATURES]); s.commit(t)
    return np.array(F, float), s
