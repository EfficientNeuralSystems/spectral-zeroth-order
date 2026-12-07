# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""CIFAR-10 CNN, per-sample SZO-kappa, SGD, learning rate 3e-3: validation accuracy over 250 epochs (mean +- 1 sd
over 3 seeds) and its last-10-epoch mean +- 95% CI per kappa."""
from style import *  # noqa: F403

d = read("kappa_curves")
ks = [0.0, 0.25, 0.5, 1.0, 2.0]
ramp = {0.0: "#c9c9c9", 0.25: "#a3a3a3", 0.5: "#7a7a7a", 1.0: COL["SZO1"], 2.0: "#3a3a3a"}
fig, axs = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"wspace": 0.32, "width_ratios": [1.4, 1]})
for i, k in enumerate(ks):
    g = d[d.kappa == k]
    curve(axs[0], g, color=ramp[k], lw=1.2, label=rf"$\kappa={k:g}$")
    last = g[g.epoch > 240].groupby("run_id")["acc"].mean()
    dot(axs[1], i, last.mean(), ci95(last), ramp[k])
axs[0].set_xlabel("Epoch")
axs[0].set_ylabel(r"Validation accuracy (\%)")
axs[0].set_xlim(0, 250)
axs[0].legend(loc="lower right", ncol=2, fontsize=7)
axs[1].set_xticks(range(len(ks)), [f"{k:g}" for k in ks])
axs[1].set_xlabel(r"Spectral exponent $\kappa$")
axs[1].set_ylabel(r"Validation accuracy (\%)")
axs[1].grid(axis="x", visible=False)
header(fig, B("CIFAR-10 CNN") + r", per-sample SZO-$\kappa$, SGD, learning rate $3\times10^{-3}$", y=0.98)
save(fig, "F_kappa_training")
