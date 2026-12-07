# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Shared look of every figure: the perturbatorch/plotting.py palette and rc (seaborn whitegrid, LaTeX cmbright),
at the printed sizes of the paper's gradient-alignment figures, drawn at the 5.5 in NeurIPS text width.
Every F*.py imports this; change a colour, name or size here and it changes everywhere."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.environ.get("FIG_OUT", os.path.join(HERE, "out"))
EXT = os.environ.get("FIG_EXT", "pdf png").split()  # FIG_EXT=pdf: no PNG previews
os.makedirs(OUT, exist_ok=True)

# perturbatorch/plotting.py get_plot_rc(font_scale=0.8) with LaTeX, then the printed sizes of the alignment figures
FS = 0.8
RC = {
    "lines.linewidth": 2.0, "lines.markersize": 5,
    "figure.titlesize": 10 * FS, "axes.titlesize": 10 * FS, "axes.labelsize": 10 * FS, "font.size": 10 * FS,
    "legend.fontsize": 10 * FS, "legend.title_fontsize": 10 * FS,
    "xtick.labelsize": 8 * FS, "ytick.labelsize": 8 * FS,
    "figure.titleweight": "normal", "axes.titleweight": "normal", "axes.labelweight": "normal",
    "axes.unicode_minus": True,
    "grid.color": "#cccccc", "grid.linestyle": "-", "grid.linewidth": 0.5, "axes.edgecolor": "#cccccc",
    "xtick.color": "#cccccc", "ytick.color": "#cccccc", "xtick.labelcolor": "black", "ytick.labelcolor": "black",
    "xtick.bottom": True, "ytick.left": True, "xtick.top": False, "ytick.right": False,
    "xtick.major.size": 4, "ytick.major.size": 4, "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    "xtick.minor.visible": False, "ytick.minor.visible": False,
    "figure.dpi": 300, "savefig.dpi": 300,
    "legend.frameon": False, "legend.loc": "upper center",
    "axes.titlepad": 6.0, "axes.labelpad": 4.0, "legend.handlelength": 2.0, "legend.handletextpad": 0.6,
    "legend.columnspacing": 1.2, "legend.borderaxespad": 0.6,
    "text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath, amssymb, cmbright}",
}
matplotlib.rcParams.update(RC)
sns.set_context("paper", font_scale=FS, rc=RC)
sns.set_style("whitegrid", rc=RC)
plt.rcParams.update({"xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlesize": 7.5})
# cmbright ships bold only at >= 9 pt; let it scale so 7.5 pt titles stay bold
plt.rcParams["text.latex.preamble"] += r"\DeclareFontShape{OT1}{cmbr}{bx}{n}{<->cmbrbx10}{}"
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

W = 5.5  # NeurIPS text width (in)
GREY = "#666666"  # panel-header grey
TASK = {"FMNIST": "Fashion-MNIST MLP", "CIFAR10": "CIFAR-10 CNN"}
RULES = ["NP", "WP", "NTWP", "SZO1", "SZOINF"]  # method order of Fig. 1
COL = {"BP": "#000000", "WP": "#313e90", "NP": "#be473e", "NTWP": "#f5b877", "SZO1": "#5d9fef", "SZOINF": "#afe6b2"}
NAME = {"BP": "BP", "NP": "NP", "WP": "WP (SZO-0)", "NTWP": "NTWP", "SZO1": "SZO-1", "SZOINF": r"SZO-$\infty$"}
OPT = {"sgd": "SGD", "adam": "Adam", "soap": "SOAP"}

# On the MLP, per-sample NP, SZO-1 and SZO-inf are the same estimator: draw the three coinciding curves interleaved
# (NP solid underneath, SZO-1 and SZO-inf as alternating dashes on top).
TIE = {"SZO1": (0, (2.5, 5)), "SZOINF": (2.5, (2.5, 5))}


def read(name):
    return pd.read_csv(os.path.join(DATA, name + ".csv"))


def unaware(d):
    """The paper set: every perturbation method activation-unaware (BP has no setting)."""
    return d[(d.rule == "BP") | ~d.aware.astype(bool)]


def ci95(v):
    v = np.asarray(v, float)
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan


def B(t):
    return r"\textbf{" + t + "}"


def style(r, ds):
    if ds == "FMNIST" and r in TIE:
        return dict(ls=TIE[r], zorder=4)
    return dict(ls="-", zorder=3 if r == "NP" else 2)


def curve(ax, g, col="acc", smooth=5, band=True, **kw):
    """Mean over seeds (+- 1 sd band) of `col` vs epoch, only where every seed has the point; centred rolling mean."""
    piv = g.pivot_table(index="epoch", columns="seed", values=col).dropna()
    if piv.empty:
        return None
    if smooth > 1:
        piv = piv.rolling(smooth, center=True, min_periods=1).mean()
    m, s = piv.mean(axis=1), piv.std(axis=1)
    line, = ax.plot(piv.index, m, **kw)
    if band and piv.shape[1] > 1:
        ax.fill_between(piv.index, m - s, m + s, color=line.get_color(), alpha=0.18, lw=0)
    return piv


def dot(ax, x, y, e, color, marker="o", ms=5.5, **kw):
    ax.errorbar(x, y, yerr=e, fmt=marker, color=color, mec="white", mew=0.8, ms=ms, elinewidth=1.2, capsize=0, **kw)


def select(runs):
    """LR selection: lowest mean last-10 validation loss among LRs where every seed completed.
    runs: one row per run (lr_sweep_runs.csv). Returns (per-LR table, selected LR)."""
    runs = runs.assign(lr=runs.lr.astype(float).round(12))
    agg = runs.groupby("lr").agg(n=("status", "size"), ok=("status", lambda s: (s == "complete").sum()),
                                 loss=("val_loss_last10", "mean"), acc=("val_acc_last10", "mean"),
                                 sd=("val_acc_last10", "std"))
    good = agg[agg.n == agg.ok]
    return agg, (good.loss.idxmin() if len(good) else np.nan)


def row_header(ax, text):
    ax.annotate(B(text), (0, 1.0), xytext=(0, 16), xycoords="axes fraction", textcoords="offset points",
                ha="left", va="bottom", fontsize=7.5, color=GREY)


def header(fig, text, y=1.0):
    fig.text(0.0, y, text, ha="left", va="bottom", fontsize=7.5, color=GREY)


def panel_letters(axs, x=-0.16, y=1.06):
    for ax, l in zip(np.ravel(axs), "abcdefgh"):
        ax.text(x, y, B(f"({l})"), transform=ax.transAxes, fontsize=9)


def legend_bottom(fig, rules, y=0.0, lw=1.5):  # 1.5 pt printed, as in Fig. 1
    h = [Line2D([], [], color=COL[r], lw=lw) for r in rules]
    fig.legend(h, [NAME[r] for r in rules], loc="upper center", bbox_to_anchor=(0.5, y), ncol=len(h),
               frameon=False, handlelength=2.2, columnspacing=1.0)


def marker_legend(fig, handles, labels, y):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=len(handles), frameon=False)


def grey_marker(marker, filled=True):
    return Line2D([], [], marker=marker, ls="none", color="#777777", ms=6, mfc="#777777" if filled else "white",
                  mec="white" if filled else "#777777")


def probe_axis(ax, ks=(1, 2, 4, 8, 16, 32)):
    """x axis = number of probes n, labelled as in Fig. 1 (maths tick labels, rotated)."""
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(ks), [f"${k}$" for k in ks], rotation=60)
    ax.set_xlabel("Number of probes")


def side_by_side(x, k, n):
    """Offset the k-th of n series in log2(x) so the error bars do not overlap."""
    return x * 2 ** (0.09 * (k - (n - 1) / 2))


def save(fig, name):
    """Top and right spines off, left and bottom at the axes edge (as seaborn's despine()); writes OUT/name.<ext>
    for every extension in FIG_EXT (default pdf and png)."""
    for ax in fig.axes:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if ax.get_xscale() == "log":
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for ext in EXT:
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", os.path.join(OUT, name + ".pdf"))
