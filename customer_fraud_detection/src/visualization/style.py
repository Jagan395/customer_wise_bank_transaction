import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..utils import config as C

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = dict(zip(C.ALGORITHMS, ("#257de0", "#f47230", "#00b894", "#f2a600")))       # colour belongs to the algorithm, never to its rank
FLAG, NEUTRAL = "#dc3c3d", "#9dc8f7"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True, "figure.facecolor": "white", "legend.frameon": False})


def save(fig, name, title=None, note=None):
    if title: fig.suptitle(title, x=.01, ha="left", fontsize=14, fontweight="bold")
    if note: fig.text(.01, -.01, note, ha="left", va="top", fontsize=8.5, color=SOFT)
    p = C.PLOTS / f"{name}.png"; p.parent.mkdir(parents=True, exist_ok=True); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); return p


def bars(ax, labels, values, colors, fmt="{:.2f}", title="", unit=""):
    b = ax.barh(labels, values, color=colors, height=.6); ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.set_title(title); ax.set_xlabel(unit); ax.set_xlim(0, max(max(values) * 1.18, 1e-9)); ax.bar_label(b, [fmt.format(v) for v in values], padding=4, color=INK, fontsize=9.5)
