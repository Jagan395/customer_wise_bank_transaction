"""Trains ONE algorithm for ONE customer from that customer's own rows. Nothing here trains two algorithms together."""
import pickle, time
import numpy as np, pandas as pd
from scipy.stats import ks_2samp, spearmanr
from ..data.loader import list_customers
from ..evaluation.threshold_calibration import calibrate, level, tail_probability
from ..features.behavioural_features import FEATURES
from ..features.build_dataset import load_features, load_stress
from ..utils import config as C, parallel
from ..utils.logging import get_logger
from . import model_registry as reg
from .tuning import selected_params


def fit_customer(algorithm, X_train, X_val, params=None, seed=C.SEED):
    """Preprocessor and model see training rows only; thresholds see validation scores only."""
    m = reg.module(algorithm); pre = m.make_preprocessor(X_train); Z = pre.transform(X_train); t = time.perf_counter(); model = m.train(Z, params, seed); sec = time.perf_counter() - t
    return model, pre, calibrate(m.score(model, Z), m.score(model, pre.transform(X_val))), sec


def train_customer(customer, algorithm, params=None, save=True):
    T = load_features(customer); X = {k: T.loc[T.split == k, FEATURES].values.astype(float) for k in ("train", "validation", "test")}; n = {k: len(v) for k, v in X.items()}
    base = {"customer_file": customer, "algorithm": algorithm, **{f"{k}_rows": v for k, v in n.items()}}
    if n["train"] < C.MIN_TRAIN[algorithm] or n["validation"] < C.MIN_VALIDATION:
        return {**base, "status": "NOT_ELIGIBLE", "reason": f"needs {C.MIN_TRAIN[algorithm]} training and {C.MIN_VALIDATION} validation rows"}
    m = reg.module(algorithm); params = selected_params(algorithm) if params is None else params; model, pre, cal, sec = fit_customer(algorithm, X["train"], X["validation"], params)
    f = lambda x: m.score(model, pre.transform(x)); s = {k: f(v) for k, v in X.items()}; L = cal["levels"]
    if not all(np.isfinite(v).all() for v in s.values()): raise ValueError("non-finite scores")
    one = []
    for i in range(30): t = time.perf_counter(); f(X["test"][i % n["test"]][None]); one.append(time.perf_counter() - t)
    t = time.perf_counter(); f(X["test"]); batch = time.perf_counter() - t
    # refit on 80% of the training rows: does the model tell the same story?
    r = np.random.default_rng(C.SEED); sub = np.sort(r.choice(n["train"], int(.8 * n["train"]), replace=False)); m2, p2, c2, _ = fit_customer(algorithm, X["train"][sub], X["validation"], params, C.SEED + 1)
    s2 = m.score(m2, p2.transform(X["test"])); a, b = s["test"] >= L["MODERATE"], s2 >= c2["levels"]["MODERATE"]; rate = lambda k, l: float((s[k] >= L[l]).mean())
    step = .05 * float(np.subtract(*np.quantile(s["validation"], [.9, .1]))); k0 = (s["test"] >= L["MODERATE"]).sum(); q = np.quantile(s["test"], [.05, .25, .5, .75, .95, .99])
    row = {**base, "status": "TRAINED", "reason": "", "train_seconds": sec, "inference_ms_one": 1e3 * float(np.median(one)), "inference_us_per_row_batch": 1e6 * batch / n["test"],
           **{f"{k}_rate_{l.lower()}": rate(k, l) for k in ("validation", "test") for l in L}, "test_flagged_high": int((s["test"] >= L["HIGH"]).sum()), "test_flagged_moderate": int(k0),
           "score_stability": float(spearmanr(s["test"], s2)[0]), "alert_consistency": float((a & b).sum() / max((a | b).sum(), 1)) if (a | b).any() else 1.0,
           "threshold_sensitivity": float(((s["test"] >= L["MODERATE"] - step).sum() - (s["test"] >= L["MODERATE"] + step).sum()) / max(k0, 1)),
           "score_shift_ks": float(ks_2samp(s["validation"], s["test"])[0]), **{f"test_score_p{int(p*100)}": float(v) for p, v in zip((.05, .25, .5, .75, .95, .99), q)}, "memory_mb": len(pickle.dumps(model)) / 1e6}
    S = load_stress(customer); st = f(S[FEATURES].values.astype(float)); S = S[["scenario", "kind", "position"]].assign(score=st, flagged=st >= L["HIGH"], split="stress")
    for k, g in S.groupby("scenario"): row[f"stress_{k}"] = float(g.flagged.mean())
    sus, leg = S[S.kind == "suspicious"], S[S.kind == "legitimate"]; row["suspicious_flagged"], row["legitimate_large_flagged"] = float(sus.groupby("scenario").flagged.mean().mean()), float(leg.groupby("scenario").flagged.mean().mean()) if len(leg) else np.nan
    row["context_separation"] = float(((sus.score.values[:, None] > leg.score.values).mean() + .5 * (sus.score.values[:, None] == leg.score.values).mean())) if len(leg) else np.nan
    if save:
        p = reg.save(algorithm, customer, model, pre, cal); row["model_mb"] = p["model"].stat().st_size / 1e6
        D = pd.concat([pd.DataFrame({"transaction_id": T.transaction_id[T.split == k].values, "split": k, "score": s[k], "level": level(cal, s[k])}) for k in ("validation", "test")] + [S], ignore_index=True)
        D["tail_probability"] = tail_probability(cal, D.score); D["anomaly_score"] = 1 - D.tail_probability; D.to_parquet(p["scores"])
    return row


def main(algorithm, customers=None, workers=None):
    log = get_logger(f"train_{algorithm}"); cs = customers or list_customers(); log.info(f"{C.LABELS[algorithm]}: {len(cs)} customers, settings {selected_params(algorithm) or 'defaults'}"); t = time.time()
    ok, bad = parallel.run(train_customer, cs, log, workers, algorithm=algorithm); d = pd.DataFrame(list(ok.values()) + [{"customer_file": c, "algorithm": algorithm, "status": "FAILED", "reason": e} for c, e in bad.items()]).sort_values("customer_file")
    C.REPORTS.mkdir(parents=True, exist_ok=True); f = C.REPORTS / f"training_{algorithm}.csv"
    if customers and f.exists():                         # a partial run updates only the customers it touched
        old = pd.read_csv(f); d = pd.concat([old[~old.customer_file.isin(d.customer_file)], d]).sort_values("customer_file")
    d.to_csv(f, index=False); log.info(f"{d.status.value_counts().to_dict()} in {time.time()-t:.0f}s"); return d
