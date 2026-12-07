# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Validation accuracy vs number of probes n after 250 epochs (last 10), mean +- 95% CI over 3 seeds; top
activation-unaware, bottom activation-aware, each method at the learning rate selected for n = 1 in that setting.
Same y range per column."""
from style import *  # noqa: F403

rows = [(read("kladder_runs"), "Activation-unaware"), (read("kladder_aware_runs"), "Activation-aware")]
fig, axs = plt.subplots(2, 2, figsize=(W, 4.4), gridspec_kw={"hspace": 0.6, "wspace": 0.28})
for j, ds in enumerate(TASK):
    for i, (kl, head) in enumerate(rows):
        ax = axs[i, j]
        for k, r in enumerate(RULES):
            t = kl[(kl.dataset == ds) & (kl.rule == r)].groupby("K")["acc_last10"].agg(["mean", ci95]).reset_index()
            x = side_by_side(t.K, k, len(RULES))
            ax.plot(x, t["mean"], color=COL[r], lw=1.0, **style(r, ds))
            ax.errorbar(x, t["mean"], yerr=t["ci95"], fmt="o", color=COL[r], mec="white", mew=0.6, ms=3.8,
                        elinewidth=1.0, capsize=1.6, capthick=1.0, zorder=5)
        probe_axis(ax)
        ax.set_ylabel(r"Validation accuracy (\%)")
        ax.set_title(B(TASK[ds]))
        if j == 0:
            row_header(ax, head)
    lo = min(a.get_ylim()[0] for a in axs[:, j])
    hi = max(a.get_ylim()[1] for a in axs[:, j])
    for a in axs[:, j]:
        a.set_ylim(lo, hi)
legend_bottom(fig, RULES)
save(fig, "F_kladder")
