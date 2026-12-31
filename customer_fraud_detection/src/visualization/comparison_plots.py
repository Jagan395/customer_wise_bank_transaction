"""Figures comparing the four algorithms across customers, and describing the whole dataset."""
import numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from ..training import model_registry as reg
from ..utils import config as C
from .style import COLOR, INK, NEUTRAL, SOFT, bars, plt, save

A = list(C.ALGORITHMS); N = [C.LABELS[a] for a in A]; K = [COLOR[a] for a in A]; BLUES = LinearSegmentedColormap.from_list("b", ["#cce3fd", "#257de0", "#0e3d7e"])


def score_distributions(customers):
    fig, ax = plt.subplots(len(customers), 4, figsize=(14, 2.5 * len(customers)), layout="constrained", squeeze=False)
    for i, c in enumerate(customers):
        for j, a in enumerate(A):
            s = pd.read_parquet(reg.paths(a, c)["scores"]); s = s[s.split == "test"].score; x = ax[i, j]; x.hist(s, 35, color=COLOR[a], rwidth=.92); t = reg.load(a, c)[2]["levels"]["HIGH"]; x.axvline(t, color=INK, lw=1.2, ls="--"); x.set_yticks([]); x.grid(False)
            if i == 0: x.set_title(N[j])
            if j == 0: x.set_ylabel(c)
    return save(fig, "comparison/01_score_distributions", "Test scores of the same customers under each algorithm", "Dashed line: the customer's HIGH threshold. Units differ between algorithms, so compare shapes and thresholds, never the numbers.")


def alert_rates(d):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.4), layout="constrained")
    for x, l in zip(ax, ("moderate", "high", "extreme")): t = 100 * C.ALERT_RATES[l.upper()]; g = 100 * d.groupby("algorithm")[f"test_rate_{l}"].mean()[A]; bars(x, N, g.values, K, "{:.2f}%", f"{l.title()} or above (target {t:g}%)", "% of test transactions"); x.axvline(t, color=INK, lw=1.2, ls="--"); x.set_xlim(0, max(g.max(), t) * 1.25)
    for x in ax[1:]: x.set_yticklabels([])
    return save(fig, "comparison/02_flagged_percentage", "Share of unseen transactions flagged", "Average over customers. Closer to the dashed target is better; more alerts does not mean better detection.")


def cost(d, r):
    q = r["quiet_latency"]; fig, ax = plt.subplots(1, 3, figsize=(14, 3.4), layout="constrained"); g = d.groupby("algorithm")
    bars(ax[0], N, [r["quiet_train"][a] for a in A], K, "{:.2f} s", "Training time per customer", "seconds, median"); bars(ax[1], N, [q[a] for a in A], K, "{:.2f} ms", "Time to score one transaction", "milliseconds, median, model only"); bars(ax[2], N, g.model_mb.mean()[A].values, K, "{:.2f} MB", "Saved model size", "MB, mean")
    for x in ax[1:]: x.set_yticklabels([])
    return save(fig, "comparison/03_cost", "Cost of each algorithm")


def stability(d):
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained")
    for x, c, t in ((ax[0], "score_stability", "Score ranking after refitting on 80% of the data"), (ax[1], "alert_consistency", "Same transactions flagged after refitting")):
        b = x.boxplot([d[d.algorithm == a][c].dropna() for a in A], orientation="horizontal", patch_artist=True, widths=.55, showfliers=False, medianprops={"color": INK, "lw": 1.6}, whis=(5, 95)); x.set_title(t); x.set_yticks(range(1, 5), N); x.invert_yaxis(); x.grid(axis="y", visible=False); x.set_xlabel("1 = identical")
        for p, k in zip(b["boxes"], K): p.set(facecolor=k, edgecolor="white")
        for i, a in enumerate(A): m = d[d.algorithm == a][c].median(); x.text(m, i + .62, f"{m:.2f}", ha="center", fontsize=9)
    ax[1].set_yticklabels([]); return save(fig, "comparison/04_stability", "How stable is each algorithm?", "Box: middle half of customers; whiskers: 5th to 95th percentile; number: median.")


def heatmap(r, n=60):
    P = r.pivot(index="customer_file", columns="algorithm", values="weighted_rank")[A]; w = P.idxmin(axis=1).map({a: i for i, a in enumerate(A)}); P = P.assign(w=w, m=P.min(axis=1)).sort_values(["w", "m"])[A]
    fig, ax = plt.subplots(figsize=(13, 3.6), layout="constrained"); im = ax.imshow(P.values.T, aspect="auto", cmap=BLUES.reversed(), vmin=1, vmax=4, interpolation="nearest"); ax.set_yticks(range(4), N); ax.grid(False); ax.set_xlabel(f"{len(P)} customers, grouped by their best algorithm"); ax.set_xticks([]); cb = fig.colorbar(im, ax=ax, pad=.01); cb.set_label("Weighted rank (1 = best)"); cb.outline.set_visible(False)
    return save(fig, "comparison/05_customer_rank_heatmap", "Weighted rank of each algorithm for every customer")


def overall(k, crit):
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2), layout="constrained", gridspec_kw={"width_ratios": [1, 1.7]}); bars(ax[0], N, k.mean_weighted_rank[A].values, K, "{:.2f}", "Overall weighted rank (lower is better)", "1 = best on everything, 4 = worst"); M = crit.loc[A].values; im = ax[1].imshow(M, cmap=BLUES.reversed(), vmin=1, vmax=4, aspect="auto"); ax[1].grid(False); ax[1].set_yticks(range(4), N); ax[1].set_xticks(range(M.shape[1]), [f"{c.replace('_', ' ')}\n({C.RANKING_WEIGHTS[c]}%)" for c in crit.columns], rotation=35, ha="right", fontsize=8.5); ax[1].set_title("Average rank on each criterion (weight)")
    for i in range(4):
        for j in range(M.shape[1]): ax[1].text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=9, color="white" if M[i, j] < 2.6 else INK)
    return save(fig, "comparison/06_overall_ranking", "Overall comparison across customers")


def stress(s):
    nice = {"stress_takeover_large_night_burst": "Large, at night, new person, burst", "stress_balance_drain_new_party": "95% of balance to a new person", "stress_rapid_small_payments_new_parties": "Rapid usual-size payments to new people", "stress_unused_channel_new_party": "Unused channel, new person", "stress_usual_amount_rare_hour_new_party": "Usual amount, rare hour, new person (subtle)", "stress_large_purchase_new_shop": "LEGITIMATE: large purchase, new shop", "stress_large_payment_known_party": "LEGITIMATE: large payment, known party"}
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.2), layout="constrained", sharey=True)
    for x, a, n in zip(ax, A, N): bars(x, list(nice.values()), 100 * s.loc[list(nice), a].values, COLOR[a], "{:.0f}%", n, "% flagged HIGH or above"); x.set_xlim(0, 118); x.axhline(4.5, color=SOFT, lw=1)
    ax[0].invert_yaxis() if not ax[0].yaxis_inverted() else None; return save(fig, "comparison/07_stress_tests", "Synthetic stress tests: share flagged at each customer's own threshold", "Made-up transactions placed in the test period. This measures sensitivity, not fraud-detection accuracy. Above the line: higher is better. Below it: lower is better.")


def dataset(d, q):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), layout="constrained"); ax = ax.ravel(); b = "#257de0"; ax[0].hist(q.usable_rows, 40, color=b, rwidth=.92); ax[0].set_title("Usable transactions per customer"); ax[0].set_ylabel("customers"); ax[1].hist(np.log10(q.median_amount), 40, color=b, rwidth=.92); ax[1].set_xticks([1.5, 2, 2.5, 3, 3.5], ["32", "100", "316", "1,000", "3,162"]); ax[1].set_title("Median transaction amount per customer"); ax[1].set_xlabel("Rs, log scale"); ax[1].set_ylabel("customers")
    ok = 100 * d.groupby("algorithm").status.apply(lambda s: (s == "TRAINED").mean())[A]; bars(ax[2], N, ok.values, K, "{:.1f}%", "Customers trained successfully", "% of customers"); w = d[d.algorithm == reg.selected_algorithm()]; ax[3].hist(100 * w.test_rate_high, np.arange(0, 6.1, .2), color=COLOR[reg.selected_algorithm()], rwidth=.92); ax[3].axvline(100 * C.ALERT_RATES["HIGH"], color=INK, ls="--", lw=1.2); ax[3].set_title(f"Alert rate per customer ({C.LABELS[reg.selected_algorithm()]}, dashed: target)"); ax[3].set_xlabel("% of test transactions flagged HIGH or above"); ax[3].set_ylabel("customers")
    return save(fig, "dataset/01_dataset_overview", "Dataset and training overview")


def selected_scores(customers):
    a = reg.selected_algorithm(); s = pd.concat([pd.read_parquet(reg.paths(a, c)["scores"], columns=["split", "anomaly_score"]) for c in customers]); s = s[s.split == "test"].anomaly_score; fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained"); ax.hist(100 * s, 50, color=COLOR[a], rwidth=.92, weights=np.full(len(s), 100 / len(s))); ax.axhline(2, color=INK, ls="--", lw=1.2); ax.set_xlabel("Calibrated anomaly score x 100"); ax.set_ylabel("% of test transactions")
    return save(fig, "dataset/02_selected_score_distribution", f"{C.LABELS[a]}: calibrated scores on unseen transactions", "Flat along the dashed line would mean perfect calibration. A rise on the right means more unusual transactions than in validation.")


def by_group(d, r, q):
    x = d.merge(r[["customer_file", "algorithm", "weighted_rank"]]).merge(q[["usable_rows", "group"]], left_on="customer_file", right_index=True); x["size"] = pd.cut(x.usable_rows, [0, 1500, 2500, 9999], labels=["Under 1,500 rows", "1,500 to 2,500", "Over 2,500"]); fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), layout="constrained")
    for p, c in zip(ax, ("size", "group")):
        g = x.groupby([c, "algorithm"], observed=True).weighted_rank.mean().unstack()[A]; y = np.arange(len(g)); 
        for i, a in enumerate(A): z = p.barh(y + (i - 1.5) * .2, g[a], .18, color=COLOR[a], label=N[i]); p.bar_label(z, [f"{v:.2f}" for v in g[a]], padding=3, fontsize=8)
        p.set_yticks(y, g.index); p.invert_yaxis(); p.grid(axis="y", visible=False); p.set_xlabel("Average weighted rank (lower is better)"); p.set_xlim(0, 4)
    ax[0].set_title("By length of history"); ax[1].set_title("By main behaviour"); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=4); return save(fig, "dataset/03_ranking_by_customer_group", "Does the ranking hold for different customers?")
