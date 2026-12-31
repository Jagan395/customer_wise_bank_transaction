"""Controlled refresh of a customer's selected model, and a test of what happens without control.

refresh(): retrains on the older 85% of the history and calibrates on the latest 15%. Rows the current model scored HIGH or above in validation and test are left out
of retraining. The new model replaces the old one only if its scores still agree with the old one and its alert rate is sensible; otherwise the old one stays."""
import json, shutil, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from ..data.loader import load_raw
from ..data.validator import validate
from ..evaluation.threshold_calibration import level
from ..features.behavioural_features import FEATURES, CustomerState
from ..features.build_dataset import load_features, rows_to_txns
from ..utils import config as C
from . import model_registry as reg
from .customer_trainer import fit_customer
from .tuning import selected_params


def refresh(customer, algorithm=None, min_agreement=.7, promote=True):
    a = algorithm or reg.selected_algorithm(); old, pre, cal = reg.load(a, customer); m = reg.module(a); T = load_features(customer); T = T[T.split != "warmup"]; X = T[FEATURES].values.astype(float); s = m.score(old, pre.transform(X))
    held = (T.split != "train").values & np.isin(level(cal, s), ["HIGH", "EXTREME"]); k = int(.85 * len(T)); tr = np.arange(len(T)) < k
    new, p2, c2, _ = fit_customer(a, X[tr & ~held], X[~tr], selected_params(a)); s2 = m.score(new, p2.transform(X)); agree = float(spearmanr(s[~tr], s2[~tr])[0]); h = ~tr; rate = float((s2[h] >= c2["levels"]["HIGH"]).mean()); ok = agree >= min_agreement and rate <= 3 * C.ALERT_RATES["HIGH"]
    r = {"customer": customer, "algorithm": a, "rows_used": int((tr & ~held).sum()), "rows_held_back_as_unusual": int((tr & held).sum()), "agreement_with_current_model": round(agree, 3), "alert_rate_high": round(rate, 4), "promoted": bool(ok and promote)}
    if r["promoted"]:
        b = C.ARTIFACTS / "previous_models" / a / customer; b.mkdir(parents=True, exist_ok=True)
        for q in list(reg.paths(a, customer).values())[:3]: shutil.copy2(q, b / q.name)               # kept for rollback
        reg.save(a, customer, new, p2, c2)
    return r


def slow_takeover(customer, algorithm=None, days=30, growth=True):
    """Synthetic drift attack at the end of the training period: one new beneficiary, every night, amount growing from the usual level to 20x (growth=True) or 20x from the first night (growth=False).
    Returns the share flagged in the last 10 days with an always-learning baseline and with the controlled one."""
    a = algorithm or reg.selected_algorithm(); model, pre, cal = reg.load(a, customer); m = reg.module(a); d, _ = validate(load_raw(customer)); d = d[d.scorable].reset_index(drop=True); T = load_features(customer); d = d[(T.split != "test").values]; out = {"customer": customer}
    tx = rows_to_txns(d)
    for mode in ("always_learn", "controlled"):
        st = CustomerState(customer); [st.commit(t) for t in tx]; base = 10 ** st.amount["DEBIT"].median(); ch = max((v, c) for (c, x, _), v in st.pattern.items() if x == "DEBIT")[1]; hit = []; day0 = (st.last_ts // 86400 + 1) * 86400
        ref = tx[-1]
        for i in range(days):
            t = ref.copy(ts=day0 + i * 86400 + 2.5 * 3600, amount=round(base * 20 ** (i / (days - 1) if growth else 1), 2), direction="DEBIT", channel=ch, party="__drift", party_type="individual", mcc=None, failed=False, balance_after=None)
            f = st.features(t); s = m.score(model, pre.transform([[f[k] for k in FEATURES]])); bad = level(cal, s)[0] in ("HIGH", "EXTREME"); hit.append(bad); st.commit(t, learn=mode == "always_learn" or not bad)
        out[mode] = float(np.mean(hit[-10:])); out[mode + "_first_flag_day"] = next((i + 1 for i, b in enumerate(hit) if b), None)
    return out
