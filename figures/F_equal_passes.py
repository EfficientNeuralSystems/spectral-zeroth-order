# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Validation accuracy vs number of probes n at an equal budget of forward passes (fig:equal-passes): the activation-
unaware runs of Fig. 11 (B = 128, each method at its learning rate for n = 1) read at epoch 500 / (n + 1), so every
point has used the same number of forward passes (n perturbed + 1 clean per example) as n = 1 after 250 epochs;
mean +- 95% CI over 3 seeds."""
from style import *  # noqa: F403

kl = read("kladder_runs")
fig, axs = plt.subplots(1, 2, figsize=(W, 2.1), gridspec_kw={"wspace": 0.28})
for ax, ds in zip(axs, TASK):
    for k, r in enumerate(RULES):
        t = kl[(kl.dataset == ds) & (kl.rule == r)].groupby("K")["acc_equal_passes"].agg(["mean", ci95]).reset_index()
        x = side_by_side(t.K, k, len(RULES))
        ax.plot(x, t["mean"], color=COL[r], lw=1.0, **style(r, ds))
        ax.errorbar(x, t["mean"], yerr=t["ci95"], fmt="o", color=COL[r], mec="white", mew=0.6, ms=3.8,
                    elinewidth=1.0, capsize=1.6, capthick=1.0, zorder=5)
    probe_axis(ax)
    ax.set_ylabel(r"Validation accuracy (\%)")
    ax.set_title(B(TASK[ds]))
legend_bottom(fig, RULES, y=-0.12)
save(fig, "F_equal_passes")
