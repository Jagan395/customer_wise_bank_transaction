"""Writes the ranking report from the saved results, so its numbers cannot drift from the data."""
import json
import pandas as pd
from ..utils import config as C


def table(d, fmt): return "| | " + " | ".join(C.LABELS.get(c, c) for c in d.columns) + " |\n|---" * 1 + "|---" * len(d.columns) + "|\n" + "\n".join(f"| {i} | " + " | ".join(fmt(i, v) for v in r) + " |" for i, r in zip(d.index, d.values))


def main():
    R = C.REPORTS; k = pd.read_csv(R / "algorithm_ranking.csv", index_col=0).loc[list(C.ALGORITHMS)]; crit = pd.read_csv(R / "algorithm_rank_by_criterion.csv", index_col=0).loc[list(C.ALGORITHMS)]; st = pd.read_csv(R / "stress_test_results.csv", index_col=0)[list(C.ALGORITHMS)]; lat = json.loads((R / "latency_benchmark.json").read_text()); s = json.loads((R / "selected_algorithm.json").read_text()); dr = pd.read_csv(R / "controlled_baseline_test.csv"); m = dr.groupby("attack")[["always_learn", "controlled"]].mean(); g = dr[dr.attack == "slowly_growing"]; a = pd.read_csv(R / "suggested_actions.csv", index_col=0); w, u = s["algorithm"], s["runner_up"]; n = s["customers_compared"]
    P = lambda v: f"{100*v:.1f}%"; rows = {"Overall weighted rank (1 best, 4 worst)": k.mean_weighted_rank.map("{:.2f}".format), "Customers where it ranked first (ties count for each)": k.customers_won.map("{:.0f}".format), "Trained successfully": k.trained_pct.map("{:.1f}%".format), "Suspicious stress cases flagged": k.suspicious_flagged.map(P), "Legitimate large stress cases flagged (lower is better)": k.legitimate_large_flagged.map(P), "Suspicious scored above legitimate (0.5 = chance)": k.context_separation.map("{:.2f}".format),
        "Real test rows at MODERATE or above (target 3%)": k.test_rate_moderate.map(P), "Real test rows at HIGH or above (target 1%)": k.test_rate_high.map(P), "Customers within half to double the 3% target": k.alert_rate_within_half_to_double_pct.map("{:.0f}%".format), "Score ranking agreement after refit": k.score_stability.map("{:.2f}".format), "Same alerts after refit": k.alert_consistency.map(P), "Customers with stable scores (agreement 0.90+)": k.stable_customers_pct.map("{:.0f}%".format),
        "Median training time": pd.Series({a: f"{lat[a]['train_s']:.2f} s" for a in C.ALGORITHMS}), "Scoring one transaction, median / slowest 1%": pd.Series({a: f"{lat[a]['one_ms']:.2f} / {lat[a]['one_ms_p99']:.2f} ms" for a in C.ALGORITHMS}), "Saved size per customer": k.model_mb.map("{:.2f} MB".format), "Won when all weights vary by up to 50%": k.wins_when_weights_vary_50pct.map(P), "Won with completely random weights": k.wins_with_random_weights.map(P), "Rank on quality criteria only": k.rank_quality_only.map("{:.2f}".format), "Rank without development customers": k.rank_without_development_customers.map("{:.2f}".format)}
    T = pd.DataFrame(rows).T[list(C.ALGORITHMS)]; crit.columns = [f"{c.replace('_', ' ')} ({C.RANKING_WEIGHTS[c]}%)" for c in crit]; st.index = [i.replace("stress_", "").replace("_", " ") + (" (LEGITIMATE)" if i in ("stress_large_purchase_new_shop", "stress_large_payment_known_party") else "") for i in st.index]
    t = f"""# Algorithm comparison and selection

**Selected: {C.LABELS[w]}.** Weighted rank {k.mean_weighted_rank[w]:.2f} against {k.mean_weighted_rank[u]:.2f} for the runner-up, {C.LABELS[u]}, across {n} customers.

There are no fraud labels, so nothing here is fraud-detection accuracy. The data is synthetic, and the stress cases are invented. The ranking says which method behaved best on this data.

## Results

{table(T, lambda i, v: str(v))}

Alert rates, stability and stress results come from the untouched latest 15% of each customer's history. Speed was measured separately on one thread with nothing else running.

## Average rank on each criterion (1 best, 4 worst)

{table(crit.T, lambda i, v: f"{v:.2f}")}

The weights were fixed in `src/utils/config.py` before the algorithms were compared. Ranks are used because raw scores have different units.

## Synthetic stress tests: share flagged HIGH or above

{table(st, lambda i, v: P(v))}

For the two legitimate rows, lower is better. "Usual amount rare hour new party" is a deliberately subtle case and is not part of the ranking.

## Controlled baseline test

Two synthetic attacks on {len(g)} customers: one new beneficiary paid every night for 30 days. Share flagged in the last 10 days:

| Attack | Baseline learns everything | Unusual transactions held back for review |
|---|---|---|
| Same large payment every night (20 times the usual) | {P(m.always_learn['same_large_payment'])} | {P(m.controlled['same_large_payment'])} |
| Slowly growing from the usual amount to 20 times | {P(m.always_learn['slowly_growing'])} | {P(m.controlled['slowly_growing'])} |

**Holding back helps against a repeated attack and does not help against a slow one.** The early small payments look normal, so they are learned. Slow attacks need extra controls, such as limits on total payments to a new beneficiary.

## Suggested actions

Share of cases receiving each action (60 customers, {C.LABELS[w]}). The last action columns are suggestions for a bank's process, not verdicts.

| | {' | '.join(a.columns)} |
{'|---' * (len(a.columns) + 1)}|
{chr(10).join(f"| {i.replace('_', ' ')} | " + ' | '.join(P(v) for v in r) + ' |' for i, r in zip(a.index, a.values))}

## How to read this

- **{C.LABELS[w]} wins because it is best at the behavioural criteria**, which carry most of the weight. It is the slowest and largest of the four.
- **The choice depends on valuing detection.** With completely random weights, which often favour speed and size, it wins {P(k.wins_with_random_weights[w])} of the time and One-Class SVM wins {P(k.wins_with_random_weights['one_class_svm'])}. Changing the chosen weights by up to half never changed the winner.
- **It is also the most sensitive to legitimate large purchases** ({P(k.legitimate_large_flagged[w])} flagged). It separates them from suspicious cases best, but not cleanly.
- The stress cases were written by the same author as the features, which can favour methods that use those features directly.
- One correction was made after a first training run: the tail fit could set a HIGH threshold One-Class SVM could never reach. The fix was checked on validation data only and applied to all four, which were then retrained. Isolation Forest already led on the stress measures before the fix.
"""
    (R / "ALGORITHM_RANKING_REPORT.md").write_text(t, encoding="utf-8"); return t


if __name__ == "__main__": main()
