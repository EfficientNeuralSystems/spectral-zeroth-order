# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Probes vs batch size at a fixed compute per step, measured (fig:bvp). CIFAR-10 CNN, SGD, activation-unaware: every
run starts from the same weights (columns: a random initialisation, or that initialisation after 3 epochs of BP) and
takes 1250 steps with n probes on a batch of B, B (n + 1) = 256 forward passes per step. y: change of validation
accuracy over those steps, each method at its learning rate selected per (n, B) from the pretrained start; mean +- sd
over 3 seeds. BP (B = 128) for the same steps is off this scale and given in the caption.
Runs: `python experiments/paper_runs.py bvp`."""
from style import *  # noqa: F403

d = read("bvp_measured_runs")
CELLS = [(1, 128), (3, 64), (15, 16), (63, 4), (255, 1)]
STARTS = [("init", "From a random initialisation"), ("mid3", "From a BP-pretrained network")]

fig, axs = plt.subplots(1, 2, figsize=(W, 2.1), gridspec_kw={"wspace": 0.28})
for ax, (st, title) in zip(axs, STARTS):
    for k, r in enumerate(RULES):
        t = d[(d.start == st) & (d.rule == r)].groupby("n")["d_acc"].agg(["mean", "std"]).reset_index()
        x = side_by_side(t.n, k, len(RULES))
        ax.plot(x, t["mean"], color=COL[r], lw=1.0, **style(r, "CIFAR10"))
        ax.errorbar(x, t["mean"], yerr=t["std"], fmt="o", color=COL[r], mec="white", mew=0.6, ms=3.5,
                    elinewidth=1.0, capsize=1.5)
    ax.axhline(0, color=GREY, lw=0.6, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks([n for n, _ in CELLS], [f"${n}$\n{b}" for n, b in CELLS])
    ax.set_ylabel(r"$\Delta$ validation acc. (pts)")
    ax.annotate(B(title), (0, 1.0), xytext=(0, 8), xycoords="axes fraction", textcoords="offset points",
                ha="left", va="bottom", fontsize=7.5, color=GREY)
fig.text(0.5, -0.04, r"Probes per step $n$ (top) and batch size $B$ (bottom)", ha="center", va="top", fontsize=8)
legend_bottom(fig, RULES, y=-0.13)
save(fig, "F_bvp")
