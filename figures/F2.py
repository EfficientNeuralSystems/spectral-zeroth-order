# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Fig. 2 (fig:performance), one row of four panels grouped by task: (a, c) test accuracy over 250 epochs, SGD, one probe per
step, 10 seeds (mean +- 1 sd, 5-epoch rolling mean); (b, d) validation accuracy (last 10 of 250 epochs) vs number
of probes, mean +- 95% CI over 3 seeds."""
from style import *  # noqa: F403

curves = unaware(read("finals_curves"))
curves = curves[curves.opt == "sgd"]
kl = read("kladder_runs")
fig, axs = plt.subplots(1, 4, figsize=(W, 1.75), gridspec_kw={"wspace": 0.55})
for j, ds in enumerate(TASK):
    ax = axs[2 * j]
    for r in RULES:
        curve(ax, curves[(curves.dataset == ds) & (curves.rule == r)], color=COL[r], lw=1.2, **style(r, ds))
    ax.set_title(B(f"({'ac'[j]}) Training, $n=1$"))
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"Test accuracy (\%)")
    ax.set_xlim(0, 250)
    ax.set_xticks([0, 100, 200])
    ax.set_ylim(*((78, 87) if ds == "FMNIST" else (10, 50)))
    row_header(ax, TASK[ds])
    ax = axs[2 * j + 1]
    for k, r in enumerate(RULES):
        t = kl[(kl.dataset == ds) & (kl.rule == r)].groupby("K")["acc_last10"].agg(["mean", ci95]).reset_index()
        x = side_by_side(t.K, k, len(RULES))
        ax.plot(x, t["mean"], color=COL[r], lw=1.0, **style(r, ds))
        ax.errorbar(x, t["mean"], yerr=t["ci95"], fmt="o", color=COL[r], mec="white", mew=0.5, ms=3.2,
                    elinewidth=0.9, capsize=1.3, capthick=0.9, zorder=5)
    probe_axis(ax)
    ax.tick_params(axis="x", labelrotation=0)  # flat labels keep the short figure readable
    ax.set_ylabel(r"Validation accuracy (\%)")
    ax.set_title(B(f"({'bd'[j]}) After 250 epochs"))
legend_bottom(fig, RULES, y=-0.08)
save(fig, "F2")
