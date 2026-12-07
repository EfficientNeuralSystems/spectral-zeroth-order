# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Fig. 14 (fig:seq-vs-sim): validation accuracy, iterative (one layer perturbed at a time) vs simultaneous (all layers at
once), SGD, one probe per step, each mode at its own selected learning rate; mean +- 1 sd over 3 seeds."""
from style import *  # noqa: F403

d = read("seq_sim_curves")
fig, axs = plt.subplots(2, 2, figsize=(W, 4.4), sharey="row", gridspec_kw={"hspace": 0.62, "wspace": 0.16})
for i, ds in enumerate(TASK):
    for j, mode in enumerate(("iterative", "simultaneous")):
        ax = axs[i, j]
        for r in RULES:
            curve(ax, d[(d["mode"] == mode) & (d.dataset == ds) & (d.rule == r)], color=COL[r], lw=1.1,
                  **style(r, ds))
        ax.set_title(B(mode.capitalize()), fontsize=8.5)
        ax.set_xlim(0, 250)
        ax.set_ylim(*((70, 91) if ds == "FMNIST" else (0, 60)))
        if i == 1:
            ax.set_xlabel("Epoch")
    row_header(axs[i, 0], TASK[ds])
    axs[i, 0].set_ylabel(r"Validation accuracy (\%)")
legend_bottom(fig, RULES)
save(fig, "F3")
