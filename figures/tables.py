# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""tables/tab_learning_rates.tex (Table A.7: selected learning rates, activation-unaware, then -aware) from data/.
tab_hparams.tex (Table A.6) and tab_timing.tex (Table A.4) are written by hand."""
from style import *  # noqa: F403

TAB = os.path.join(HERE, "tables")
HEAD = [r"\begin{tabular}{lcccccc}", r"\toprule",
        r" & \multicolumn{3}{c}{Fashion-MNIST} & \multicolumn{3}{c}{CIFAR-10} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"\textbf{Method} & SGD & Adam & SOAP & SGD & Adam & SOAP \\", r"\midrule"]


def write(lines, name):
    open(os.path.join(TAB, name), "w").write("\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    print("wrote", os.path.join(TAB, name))


def fmt(x):
    e = int(np.floor(np.log10(x) + 1e-9))
    m = x / 10 ** e
    return f"$10^{{{e}}}$" if abs(m - 1) < 1e-6 else f"${m:g}\\times10^{{{e}}}$"


lr = read("learning_rates").set_index(["dataset", "opt", "rule"]).lr
lines = list(HEAD)
for r in ["BP"] + RULES:
    cells = [fmt(lr[(ds, o, r)]) if not np.isnan(lr[(ds, o, r)]) else "--" for ds in TASK for o in OPT]
    lines.append(f"{NAME[r]} & " + " & ".join(cells) + r" \\")
# Activation-aware block: the selection rule (style.select) applied to the aware sweeps (the stars of Fig. lr-sweeps)
aw = {k: select(g)[1] for k, g in read("lr_sweep_aware_runs").groupby(["dataset", "opt", "rule"])}
lines += [r"\midrule", r"\multicolumn{7}{l}{\textit{Activation-aware}} \\"]
for r in RULES:
    cells = [fmt(aw[(ds, o, r)]) if not np.isnan(aw.get((ds, o, r), np.nan)) else "--" for ds in TASK for o in OPT]
    lines.append(f"{NAME[r]} & " + " & ".join(cells) + r" \\")
write(lines, "tab_learning_rates.tex")
