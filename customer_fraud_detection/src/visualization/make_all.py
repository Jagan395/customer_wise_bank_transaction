"""Creates every figure from the saved results."""
import json
import numpy as np, pandas as pd
from ..data.loader import list_customers
from ..evaluation.customer_evaluator import load_results
from ..features.build_dataset import load_features
from ..utils import config as C, parallel
from ..utils.logging import get_logger
from . import comparison_plots as P
from .customer_plots import customer_page


def _sum(c):
    T = load_features(c); s = T.channel.value_counts(normalize=True); upi = s.get("UPI", 0); cash = sum(s.get(k, 0) for k in ("ATM", "CASH", "AEPS"))
    return {"median_amount": float(T.amount.median()), "group": "Mostly cash or AePS" if cash >= .25 else "Receives more than pays" if (T.direction == "CREDIT").mean() > .5 else "Everyday UPI spender" if upi >= .7 else "Mixed channels"}


def main(pages=12):
    log = get_logger("plots"); d = load_results(); ok = d[d.status == "TRAINED"]; r = pd.read_csv(C.REPORTS / "customer_algorithm_comparison.csv"); q = pd.read_csv(C.REPORTS / "data_quality_by_customer.csv", index_col=0); cs = list_customers(); q = q.join(pd.DataFrame(parallel.run(_sum, cs)[0]).T); q["median_amount"] = q.median_amount.astype(float)
    k = pd.read_csv(C.REPORTS / "algorithm_ranking.csv", index_col=0); crit = pd.read_csv(C.REPORTS / "algorithm_rank_by_criterion.csv", index_col=0); s = pd.read_csv(C.REPORTS / "stress_test_results.csv", index_col=0); lat = json.loads((C.REPORTS / "latency_benchmark.json").read_text())
    show = np.random.default_rng(C.SEED + 1).choice(cs, pages, replace=False).tolist(); P.score_distributions(show[:4]); P.alert_rates(ok); P.cost(ok, {"quiet_train": {a: lat[a]["train_s"] for a in C.ALGORITHMS}, "quiet_latency": {a: lat[a]["one_ms"] for a in C.ALGORITHMS}}); P.stability(ok); P.heatmap(r[r.weighted_rank.notna()]); P.overall(k, crit); P.stress(s); P.dataset(d, q); P.selected_scores(cs); P.by_group(ok, r, q)
    done, bad = parallel.run(customer_page, sorted(show), log); log.info(f"{len(list(C.PLOTS.rglob('*.png')))} figures in {C.PLOTS}")
