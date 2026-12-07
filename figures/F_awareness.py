# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Final test accuracy (last 10 of 250 epochs), SGD, activation-unaware (open circles) vs activation-aware (filled
diamonds), each at its own selected learning rate; mean +- 95% CI over 10 seeds."""
from style import *  # noqa: F403

d = read("finals_runs")
d = d[d.opt == "sgd"]
fig, axs = plt.subplots(1, 2, figsize=(W, 2.4), gridspec_kw={"wspace": 0.3})
for ax, ds in zip(axs, TASK):
    for i, r in enumerate(RULES):
        pts = []
        for aw, mk in ((False, "o"), (True, "D")):
            v = d[(d.dataset == ds) & (d.rule == r) & (d.aware == aw)].acc_last10
            if v.empty:
                continue
            x = i + (0.15 if aw else -0.15)
            ax.errorbar(x, v.mean(), yerr=ci95(v), fmt=mk, color=COL[r], ms=5, elinewidth=1.2, capsize=1.6,
                        mfc=COL[r] if aw else "white", mec="white" if aw else COL[r], mew=0.8 if aw else 1.2)
            pts.append((x, v.mean()))
        if len(pts) == 2:
            ax.plot(*zip(*pts), color=COL[r], lw=0.9, zorder=0)
    ax.set_xticks(range(len(RULES)), [NAME[r] for r in RULES], rotation=40, ha="right")
    ax.set_ylabel(r"Test accuracy (\%)")
    ax.set_title(B(TASK[ds]))
    ax.grid(axis="x", visible=False)
h = [Line2D([], [], marker="o", ls="none", color="#777777", mfc="white", ms=6),
     Line2D([], [], marker="D", ls="none", color="#777777", ms=6)]
marker_legend(fig, h, ["activation-unaware", "activation-aware"], y=1.08)
save(fig, "F_awareness")
