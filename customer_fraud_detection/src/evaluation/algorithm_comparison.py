"""Ranks the four algorithms inside each customer, then across all customers. The weights were fixed in config.py beforehand.
Ranks are used because raw scores of different algorithms have different units and must not be compared."""
import json
import numpy as np, pandas as pd
from ..utils import config as C
from ..utils.logging import get_logger
from .customer_evaluator import HIGHER, load_results, measures


def rank(M, weights=None):
    w = pd.Series(weights or C.RANKING_WEIGHTS, dtype=float); R = M.set_index(["customer_file", "algorithm"])
    r = pd.DataFrame({c: R[c].groupby(level=0).rank(ascending=c not in HIGHER) for c in w.index}); r["weighted_rank"] = (r * w).sum(axis=1, min_count=len(w)) / w.sum(); return r


def main():
    log = get_logger("compare"); d = load_results(); from ..training.tuning import development_customers; dev = set(development_customers()); ok = d[d.status == "TRAINED"]; M = measures(ok); full = M.groupby("customer_file").algorithm.transform("size") == len(C.ALGORITHMS)
    r = rank(M[full]).reset_index(); r["place"] = r.groupby("customer_file").weighted_rank.rank(method="min"); r["development_customer"] = r.customer_file.isin(dev)
    d.merge(r[["customer_file", "algorithm", "weighted_rank", "place", "development_customer"]], how="left").sort_values(["customer_file", "algorithm"]).to_csv(C.REPORTS / "customer_algorithm_comparison.csv", index=False)
    g = lambda x: x.groupby("algorithm").agg(mean_weighted_rank=("weighted_rank", "mean"), customers_won=("place", lambda p: int((p == 1).sum())), customers_last_or_third=("place", lambda p: int((p >= 3).sum())))
    A = g(r).join(pd.DataFrame({"trained_pct": 100 * d.groupby("algorithm").status.apply(lambda s: (s == "TRAINED").mean())})).join(ok.groupby("algorithm").agg(
        suspicious_flagged=("suspicious_flagged", "mean"), legitimate_large_flagged=("legitimate_large_flagged", "mean"), context_separation=("context_separation", "mean"), test_rate_moderate=("test_rate_moderate", "mean"), test_rate_high=("test_rate_high", "mean"), test_rate_extreme=("test_rate_extreme", "mean"),
        score_stability=("score_stability", "mean"), alert_consistency=("alert_consistency", "mean"), threshold_sensitivity=("threshold_sensitivity", "median"), score_shift_ks=("score_shift_ks", "median"), train_seconds=("train_seconds", "median"), inference_ms_one=("inference_ms_one", "median"), model_mb=("model_mb", "mean"), memory_mb=("memory_mb", "mean")))
    A["alert_rate_within_half_to_double_pct"] = 100 * ok.groupby("algorithm").test_rate_moderate.apply(lambda s: s.between(.015, .06).mean()); A["stable_customers_pct"] = 100 * ok.groupby("algorithm").score_stability.apply(lambda s: (s >= .9).mean()); A = A.sort_values("mean_weighted_rank")
    # would different weights change the answer?
    rng = np.random.default_rng(C.SEED); W = np.array(list(C.RANKING_WEIGHTS.values()), float); K = r.pivot(index="customer_file", columns="algorithm"); cube = np.stack([K[c].values for c in C.RANKING_WEIGHTS], 2); algs = K["place"].columns; wins = np.zeros(len(algs)); 
    for _ in range(2000): w = rng.dirichlet(np.ones(len(W))); wins[(cube @ w).mean(0).argmin()] += 1
    half = np.zeros(len(algs))
    for _ in range(2000): half[(cube @ (W * rng.uniform(.5, 1.5, len(W)))).mean(0).argmin()] += 1
    A["wins_when_weights_vary_50pct"] = pd.Series(half / 2000, algs); A["wins_with_random_weights"] = pd.Series(wins / 2000, algs); q = [c for c in C.RANKING_WEIGHTS if c not in ("latency", "training_time", "model_size")]
    A["rank_quality_only"] = r.assign(z=(r[q] * pd.Series({c: C.RANKING_WEIGHTS[c] for c in q})).sum(axis=1) / sum(C.RANKING_WEIGHTS[c] for c in q)).groupby("algorithm").z.mean(); A["rank_without_development_customers"] = r[~r.development_customer].groupby("algorithm").weighted_rank.mean()
    crit = r.groupby("algorithm")[list(C.RANKING_WEIGHTS)].mean(); A.round(4).to_csv(C.REPORTS / "algorithm_ranking.csv"); crit.round(3).to_csv(C.REPORTS / "algorithm_rank_by_criterion.csv"); stress = ok.groupby("algorithm")[[c for c in ok if c.startswith("stress_")]].mean().T; stress.round(3).to_csv(C.REPORTS / "stress_test_results.csv")
    best = A.index[0]; (C.REPORTS / "selected_algorithm.json").write_text(json.dumps({"algorithm": best, "mean_weighted_rank": round(float(A.mean_weighted_rank.iloc[0]), 4), "runner_up": A.index[1], "customers_compared": int(r.customer_file.nunique()), "weights": C.RANKING_WEIGHTS}, indent=1))
    log.info(f"winner: {best}\n{A.T.round(3).to_string()}\n{crit.T.round(2).to_string()}\n{stress.round(3).to_string()}"); return A
