"""One-page picture of a customer: behaviour and the selected model's scores."""
import numpy as np, pandas as pd
from ..features.build_dataset import load_features
from ..training import model_registry as reg
from ..utils import config as C
from .style import FLAG, INK, NEUTRAL, SOFT, plt, save


def customer_page(customer, algorithm=None):
    a = algorithm or reg.selected_algorithm(); T = load_features(customer); s = pd.read_parquet(reg.paths(a, customer)["scores"]); s = s[s.split != "stress"].merge(T[["transaction_id", "timestamp", "amount", "channel"]], on="transaction_id"); hit = s.level.isin(["HIGH", "EXTREME"]); cal = reg.load(a, customer)[2]
    fig, ax = plt.subplots(4, 2, figsize=(13, 14), layout="constrained"); ax = ax.ravel(); day = T.timestamp.dt.normalize(); blue = "#257de0"
    ax[0].scatter(T.timestamp, T.amount, s=6, color=NEUTRAL, linewidths=0, label="Transaction"); f = s[hit]; ax[0].scatter(f.timestamp, f.amount, s=30, color=FLAG, marker="^", label="Flagged (validation and test)"); ax[0].set_yscale("log"); ax[0].set_title("Transaction amount over time"); ax[0].set_ylabel("Rs, log scale"); ax[0].legend(loc="upper left", fontsize=8.5)
    w = T.groupby(day.dt.to_period("W").dt.start_time).size().iloc[1:-1]; ax[1].plot(w.index, w.values, color=blue, lw=2); ax[1].set_ylim(0); ax[1].set_title("Transactions per week")
    ax[2].hist(np.log10(T.amount), 40, color=blue, rwidth=.9); t = np.arange(0, 7); ax[2].set_xticks(t, ["1", "10", "100", "1k", "10k", "1 lakh", "10 lakh"]); ax[2].set_xlim(0, max(np.log10(T.amount.max()) + .2, 4)); ax[2].set_title("Distribution of amounts"); ax[2].set_xlabel("Rs, log scale")
    h = T.timestamp.dt.hour.value_counts(normalize=True).reindex(range(24), fill_value=0) * 100; ax[3].bar(h.index, h.values, color=blue, width=.8); ax[3].set_xticks(range(0, 24, 3)); ax[3].set_title("Hour of day"); ax[3].set_ylabel("% of transactions")
    c = T.channel.value_counts(normalize=True).head(7) * 100; b = ax[4].barh(c.index, c.values, color=blue, height=.6); ax[4].invert_yaxis(); ax[4].bar_label(b, [f"{v:.1f}%" for v in c.values], padding=4, color=INK, fontsize=9); ax[4].set_xlim(0, c.max() * 1.15); ax[4].grid(axis="y", visible=False); ax[4].set_title("Payment channels")
    ax[5].scatter(s.timestamp, s.score, s=9, color=NEUTRAL, linewidths=0); ax[5].scatter(f.timestamp, f.score, s=30, color=FLAG, marker="^"); L = cal["levels"]
    for k in L: ax[5].axhline(L[k], color=SOFT, lw=1, ls="--"); ax[5].annotate(k.title(), (1.005, L[k]), xycoords=("axes fraction", "data"), va="center", fontsize=8.5, color=SOFT)
    ax[5].axvline(s.timestamp[s.split == "test"].min(), color=INK, lw=1); ax[5].set_title("Anomaly score over time (line: test period starts)")
    for x, col, name, lg in ((ax[6], "amount", "Amount: normal and flagged", True), (ax[7], "hour", "Hour: normal and flagged", False)):
        v = s.assign(hour=s.timestamp.dt.hour)[col]; B = np.logspace(0, np.log10(max(v.max(), 10)) + .1, 25) if lg else np.arange(25)
        for m, cc, n in ((~hit, NEUTRAL, "Not flagged"), (hit, FLAG, "Flagged")):
            if m.any(): x.hist(v[m], B, weights=np.full(m.sum(), 100 / m.sum()), histtype="stepfilled" if n[0] == "N" else "step", color=cc, lw=2, label=f"{n} ({m.sum()})")
        if lg: x.set_xscale("log"); x.set_xlabel("Rs, log scale")
        x.set_title(name); x.set_ylabel("% within each set"); x.legend(fontsize=8.5)
    for x in (ax[0], ax[1], ax[5]): x.tick_params(axis="x", rotation=25)
    return save(fig, f"customers/{customer}", f"{customer}: behaviour and {C.LABELS[a]} alerts", "Flagged means unusual for this customer (level HIGH or above). It does not mean fraud. Data is synthetic.")
