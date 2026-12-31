"""Replays a customer's history in time order and writes one feature row per transaction."""
import pickle, zlib
import numpy as np, pandas as pd
from ..data.loader import load_raw
from ..data.validator import validate
from ..evaluation.stress_tests import SCENARIOS, make
from ..utils import config as C
from .behavioural_features import CustomerState, FEATURES, Txn

EPOCH = pd.Timestamp("1970-01-01"); N_STRESS = 25


def rows_to_txns(d):
    none = lambda s: [v if isinstance(v, str) and v else None for v in s]
    return [Txn(ts, a, di, ch, p, pt, m, ac, st == "FAILED", b, i) for ts, a, di, ch, p, pt, m, ac, st, b, i in zip(
        (d.timestamp - EPOCH).dt.total_seconds(), d.amount.astype(float), d.direction, d.channel, none(d.counterparty), d.counterparty_type.fillna("unknown"),
        none(d.mcc), d.account_id, d.status, d.balance_after, d.transaction_id)]


def split_labels(n):
    """Chronological: warm-up, then 70% train, 15% validation, 15% test."""
    w = max(C.WARMUP_ROWS, int(C.WARMUP_FRACTION * n)); m = max(n - w, 0); a, b = w + int(m * C.TRAIN_FRACTION), w + int(m * (C.TRAIN_FRACTION + C.VALIDATION_FRACTION))
    return np.array(["warmup"] * min(w, n) + ["train"] * (a - w) + ["validation"] * (b - a) + ["test"] * (n - b))[:n]


def replay(txns, scorable, stress_at=(), rng=None, customer=""):
    state = CustomerState(customer); F, S = [], []; k = 0
    for t, ok in zip(txns, scorable):
        if not ok:                                   # bank entries only refresh the known balance
            if t.balance_after == t.balance_after: state.balance[t.account] = t.balance_after
            continue
        if k in stress_at:
            for name, (h, extra) in make(state, t, rng).items(): S.append({"scenario": name, "kind": SCENARIOS[name], "position": k, **state.features(h, extra)})
        F.append(state.features(t)); state.commit(t); k += 1
    return state, F, S


def build(customer, save=True):
    """Creates features for one customer from that customer's file only. Returns the data-quality report."""
    d, rep = validate(load_raw(customer)); rep = {"customer_file": customer, **rep}
    if not len(d): return rep
    s = d[d.scorable].reset_index(drop=True); split = split_labels(len(s)); rng = np.random.default_rng([C.SEED, zlib.crc32(customer.encode())])
    at = np.flatnonzero((split == "test") & (s.direction == "DEBIT") & (s.status == "SUCCESS")); at = set(rng.choice(at, min(N_STRESS, len(at)), replace=False).tolist())
    state, F, S = replay(rows_to_txns(d), d.scorable, at, rng, customer)
    T = pd.DataFrame(F, columns=FEATURES).astype("float32"); T.insert(0, "split", split); T["month"] = s.timestamp.dt.month
    for c in ("transaction_id", "timestamp", "amount", "direction", "channel", "counterparty_type", "status"): T[c] = s[c]
    rep.update({f"{k}_rows": int((split == k).sum()) for k in ("warmup", "train", "validation", "test")}, customer_id=d.customer_id.iloc[0])
    for a, m in C.MIN_TRAIN.items(): rep[f"eligible_{a}"] = bool(rep["train_rows"] >= m and rep["validation_rows"] >= C.MIN_VALIDATION)
    if save:
        for sub in ("features", "stress"): (C.PROCESSED / sub).mkdir(parents=True, exist_ok=True)
        T.to_parquet(C.PROCESSED / "features" / f"{customer}.parquet"); pd.DataFrame(S).to_parquet(C.PROCESSED / "stress" / f"{customer}.parquet")
        C.STATES.mkdir(parents=True, exist_ok=True)
        with open(C.STATES / f"{customer}.pkl", "wb") as f: pickle.dump(state, f)
    return rep


def load_features(customer, split=None):
    T = pd.read_parquet(C.PROCESSED / "features" / f"{customer}.parquet"); return T if split is None else T[T.split == split].reset_index(drop=True)


def load_stress(customer): return pd.read_parquet(C.PROCESSED / "stress" / f"{customer}.parquet")
