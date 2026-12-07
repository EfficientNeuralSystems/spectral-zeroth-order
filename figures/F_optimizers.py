# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Final test accuracy (last 10 of 250 epochs) per method and optimizer, mean +- 95% CI (SGD 10 seeds, Adam and
SOAP 5 seeds)."""
from style import *  # noqa: F403

ft = unaware(read("finals_runs")).groupby(["dataset", "opt", "rule"])["acc_last10"].agg(["mean", ci95])
mk = {"sgd": "o", "adam": "^", "soap": "s"}
off = {"sgd": -0.22, "adam": 0.0, "soap": 0.22}
fig, axs = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={"wspace": 0.28})
for ax, ds in zip(axs, TASK):
    rules = RULES
    for i, r in enumerate(rules):
        ys = []
        for o in mk:
            if (ds, o, r) in ft.index:
                v = ft.loc[(ds, o, r)]
                dot(ax, i + off[o], v["mean"], v["ci95"], COL[r], marker=mk[o], zorder=3)
                ys.append((i + off[o], v["mean"]))
        ax.plot(*zip(*ys), color=COL[r], lw=0.9, alpha=0.7, zorder=2)
    ax.set_xticks(range(len(rules)), [NAME[r] for r in rules], rotation=40, ha="right")
    ax.set_ylabel(r"Test accuracy (\%)")
    ax.set_title(B(TASK[ds]))
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.6, len(rules) - 0.4)
    ax.set_ylim(*((81, 89.5) if ds == "FMNIST" else (35, 62)))
h = [Line2D([], [], marker=mk[o], ls="none", color="#777777", mec="white", ms=6) for o in mk]
marker_legend(fig, h, list(OPT.values()), y=1.07)
save(fig, "F_optimizers")
