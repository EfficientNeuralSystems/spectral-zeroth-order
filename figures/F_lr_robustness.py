# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Validation accuracy (last 10 of 250 epochs, mean over 3 seeds) vs learning rate; only LRs where every seed
completed; star = selected LR (lowest validation loss). Rows: the two tasks activation-unaware, then
activation-aware; x shared per optimiser column, y per task."""
from style import *  # noqa: F403

un, aw = read("lr_sweep_runs"), read("lr_sweep_aware_runs")
rows = [(un, ds, TASK[ds]) for ds in TASK] + [(aw, ds, TASK[ds] + ", activation-aware") for ds in TASK]
fig, axs = plt.subplots(4, 3, figsize=(W, 7.0), sharex="col", sharey="row", gridspec_kw={"hspace": 0.8, "wspace": 0.16})
for i, (d, ds, head) in enumerate(rows):
    for j, o in enumerate(OPT):
        ax = axs[i, j]
        for r in RULES:
            g = d[(d.dataset == ds) & (d.opt == o) & (d.rule == r)]
            if g.empty:
                continue
            agg, best = select(g)
            agg = agg[agg.n == agg.ok].sort_index()
            ax.plot(agg.index, agg.acc, color=COL[r], lw=1.1, **style(r, ds))
            ax.plot(agg.index, agg.acc, "o", color=COL[r], mec="white", mew=0.6, ms=3.5)
            if not np.isnan(best):
                ax.plot([best], [agg.acc[best]], "*", color=COL[r], mec="black", mew=0.4, ms=8, zorder=5)
        ax.set_xscale("log")
        ax.tick_params(labelbottom=True)  # tick labels on every row despite the shared x
        if i == 0:
            ax.set_title(B(OPT[o]), fontsize=8.5)
        if i == len(rows) - 1:
            ax.set_xlabel("Learning rate")
        ax.set_ylim(*((60, 91) if ds == "FMNIST" else (10, 70)))
    axs[i, 0].set_ylabel(r"Validation accuracy (\%)")
    row_header(axs[i, 0], head)
fig.subplots_adjust(bottom=0.08)
legend_bottom(fig, RULES, y=0.03)
save(fig, "F_lr_robustness")
