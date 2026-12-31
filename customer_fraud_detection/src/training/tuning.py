"""Hyperparameter study for ONE algorithm on a fixed set of development customers. Uses training and validation rows only.

No labels exist, so three label-free qualities are measured:
  structure  - AUC between real validation rows and scrambled rows (half: each feature shuffled separately, so impossible combinations;
               half: uniform noise across the training range). These rows are unrelated to the stress scenarios used later.
  stability  - rank agreement of validation scores after refitting on a random 80% of the training rows
  transfer   - thresholds set on the first half of validation: how close is the alert rate on the second half to 3%?
objective = 0.5 structure + 0.25 stability + 0.25 transfer"""
import importlib, json, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from ..data.loader import list_customers
from ..evaluation.threshold_calibration import METHODS
from ..features.behavioural_features import FEATURES
from ..features.build_dataset import load_features
from ..utils import config as C, parallel
from ..utils.logging import get_logger

STUDY = {                                                  # one setting changed at a time from the defaults, plus a few combinations
    "isolation_forest": [{}, {"n_estimators": 100}, {"n_estimators": 400}, {"max_samples": 128}, {"max_samples": 512}, {"max_samples": 1.0}, {"max_features": 0.5}, {"max_features": 0.75},
                         {"bootstrap": True}, {"contamination": 0.01}, {"max_samples": 512, "max_features": 0.5}, {"max_samples": 1.0, "max_features": 0.5}],
    "autoencoder": [{}, {"latent": 4}, {"latent": 12}, {"latent": 16}, {"hidden": 16}, {"hidden": 48}, {"noise": 0.0}, {"noise": 0.3}, {"weight_decay": 1e-2}, {"hidden": 48, "latent": 12, "noise": 0.3}],
    "local_outlier_factor": [{}, {"n_neighbors": 5}, {"n_neighbors": 10}, {"n_neighbors": 10, "metric": "manhattan"}, {"n_neighbors": 20}, {"n_neighbors": 50}, {"n_neighbors": 100}, {"metric": "manhattan"}, {"metric": "chebyshev"}, {"contamination": 0.01}, {"n_neighbors": 50, "metric": "manhattan"}, {"n_neighbors": 100, "metric": "manhattan"}],
    "one_class_svm": [{}, {"nu": 0.01}, {"nu": 0.02}, {"nu": 0.1}, {"gamma": 0.003}, {"gamma": 0.01}, {"gamma": 0.1}, {"gamma": 0.2}, {"gamma": 0.5}, {"kernel": "linear"}, {"kernel": "sigmoid"}, {"kernel": "poly", "degree": 3}, {"nu": 0.02, "gamma": 0.01}, {"nu": 0.1, "gamma": 0.01}]}


def development_customers():
    c = list_customers(); return sorted(np.random.default_rng(C.SEED).choice(c, min(C.N_DEVELOPMENT_CUSTOMERS, len(c)), replace=False).tolist())


def study_customer(customer, algorithm):
    m = importlib.import_module(f"src.models.{algorithm}"); T = load_features(customer); X = T.loc[T.split == "train", FEATURES].values.astype(float); V = T.loc[T.split == "validation", FEATURES].values.astype(float)
    pre = m.make_preprocessor(X); Z, Q = pre.transform(X), pre.transform(V); r = np.random.default_rng(C.SEED); n = len(Q); out = []
    fake = np.column_stack([r.choice(Z[:, j], n) for j in range(Z.shape[1])]); u = r.uniform(np.quantile(Z, .005, 0), np.quantile(Z, .995, 0), (n, Z.shape[1])); h = len(Q) // 2; sub = np.sort(r.choice(len(Z), int(.8 * len(Z)), replace=False))
    for p in STUDY[algorithm]:
        t = time.perf_counter(); a = m.train(Z, p, C.SEED); t = time.perf_counter() - t; s = m.score(a, Q); b = m.train(Z[sub], p, C.SEED + 1); y = np.r_[np.zeros(n), np.ones(n)]
        auc = np.mean([roc_auc_score(y, np.r_[s, m.score(a, f)]) for f in (fake, u)]); row = {"customer_file": customer, "params": json.dumps(p), "structure": auc, "stability": spearmanr(s, m.score(b, Q))[0], "train_seconds": t}
        tr = m.score(a, Z)
        for k, f in METHODS.items(): row["rate_" + k] = float((s[h:] >= f(tr, s[:h], .03)).mean())
        out.append(row)
    return out


def main(algorithm, workers=None):
    log = get_logger(f"tune_{algorithm}"); cs = development_customers(); ok, bad = parallel.run(study_customer, cs, log, workers, algorithm=algorithm); d = pd.DataFrame([r for v in ok.values() for r in v]).fillna({"stability": 0})
    d["transfer"] = 1 - (np.log2((d.rate_validation_tail_fit + .005) / .035).abs() / 3).clip(upper=1); d["objective"] = .5 * d.structure + .25 * d.stability + .25 * d.transfer
    g = d.groupby("params").agg(objective=("objective", "mean"), sem=("objective", "sem"), structure=("structure", "mean"), stability=("stability", "mean"), transfer=("transfer", "mean"), train_seconds=("train_seconds", "mean")).sort_values("objective", ascending=False)
    best = g.objective.max(); near = g[g.objective >= best - .002]; pick = near.train_seconds.idxmin()           # among practically equal settings take the cheapest
    out = C.REPORTS / "tuning"; out.mkdir(parents=True, exist_ok=True); g.round(4).to_csv(out / f"{algorithm}.csv")
    thr = d[d.params == pick][[c for c in d if c.startswith("rate_")]]; pd.DataFrame({"mean_rate_target_3pct": thr.mean(), "mean_abs_log2_error": np.log2((thr + .005) / .035).abs().mean()}).round(4).to_csv(out / f"{algorithm}_threshold_methods.csv")
    (out / f"{algorithm}_selected.json").write_text(json.dumps({"params": json.loads(pick), "development_customers": cs, "failed": bad}, indent=1)); log.info(f"selected {pick}\n{g.round(4).to_string()}"); return g


def selected_params(algorithm):
    f = C.REPORTS / "tuning" / f"{algorithm}_selected.json"; return json.loads(f.read_text())["params"] if f.exists() else {}
