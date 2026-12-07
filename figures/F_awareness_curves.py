# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Fig. 4: the training curves of Fig. 2 (a, c) twice, every method activation-unaware (top) and activation-aware
(bottom); SGD test accuracy, 10 seeds (mean +- 1 sd), each run at its own selected learning rate."""
from style import *  # noqa: F403

d = read("finals_curves")
d = d[d.opt == "sgd"]
fig, axs = plt.subplots(2, 2, figsize=(W, 4.3), gridspec_kw={"hspace": 0.55, "wspace": 0.28})
for i, (lab, aw) in enumerate([("Activation-unaware", False), ("Activation-aware", True)]):
    for j, ds in enumerate(TASK):
        ax = axs[i, j]
        for r in RULES:
            curve(ax, d[(d.dataset == ds) & (d.rule == r) & (d.aware == aw)], color=COL[r], lw=1.4, **style(r, ds))
        ax.set_title(B(TASK[ds]))
        ax.set_xlabel("Epoch")
        ax.set_ylabel(r"Test accuracy (\%)")
        ax.set_xlim(0, 250)
        ax.set_ylim(*((78, 89) if ds == "FMNIST" else (10, 52)))
    row_header(axs[i, 0], lab)
panel_letters(axs)
legend_bottom(fig, RULES)
save(fig, "F_awareness_curves")
