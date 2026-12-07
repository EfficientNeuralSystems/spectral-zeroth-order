# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Test accuracy over 250 epochs for SGD, Adam and SOAP, each method at its selected learning rate; mean +- 1 sd
(SGD 10 seeds, Adam and SOAP 5 seeds), 5-epoch rolling mean."""
from style import *  # noqa: F403

d = unaware(read("finals_curves"))
fig, axs = plt.subplots(2, 3, figsize=(W, 4.1), sharey="row", gridspec_kw={"hspace": 0.62, "wspace": 0.16})
for i, ds in enumerate(TASK):
    for j, o in enumerate(OPT):
        ax = axs[i, j]
        for r in RULES:
            curve(ax, d[(d.dataset == ds) & (d.opt == o) & (d.rule == r)], color=COL[r], lw=1.1, **style(r, ds))
        ax.set_title(B(OPT[o]), fontsize=8.5)
        ax.set_xlim(0, 250)
        ax.set_ylim(*((78, 89.5) if ds == "FMNIST" else (10, 62)))
        if i == 1:
            ax.set_xlabel("Epoch")
    axs[i, 0].set_ylabel(r"Test accuracy (\%)")
    row_header(axs[i, 0], TASK[ds])
legend_bottom(fig, RULES)
save(fig, "F_curves_optimizers")
