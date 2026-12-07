# Figures and tables

These scripts draw the training-result figures and tables of the paper from the per-run data in `data/`. Each
script reads only `data/*.csv`; shared colours, names, sizes and the learning-rate selection rule live in
`style.py`.

    PYTHON=../.venv/bin/python sh make_all.sh   # every figure into out/ (PDF and PNG), and tables/tab_learning_rates.tex
    ../.venv/bin/python F2.py                   # one figure
    FIG_OUT=<dir> FIG_EXT=pdf sh make_all.sh    # PDFs only, into <dir>

Figure text is set by LaTeX, so a TeX installation with the `cmbright` package is needed in addition to the
Python environment of the repository.

Unless a figure says otherwise, every run is activation-unaware and uses the same recipe: SGD without momentum,
batch 128, perturbation scale 1e-4, one probe per step, iterative (sequential) layer probing, adaptive gradient
clipping, FP32, 250 epochs, each method at its own selected learning rate (Table A.7).

| Script | Paper | Data |
|---|---|---|
| `F2.py` | Fig. 2: training curves and accuracy vs number of probes | `finals_curves`, `kladder_runs` |
| `F_awareness.py` | Fig. 3: final accuracy with and without activation awareness (App. G) | `finals_runs` |
| `F_awareness_curves.py` | Fig. 4: training curves with and without activation awareness (App. G) | `finals_curves` |
| `F_kappa_training.py` | Fig. 8: training with per-sample SZO-κ over κ (App. K) | `kappa_curves` |
| `F_optimizers.py` | Fig. 9: final test accuracy per optimiser (App. L) | `finals_runs` |
| `F_curves_optimizers.py` | Fig. 10: training curves per optimiser (App. L) | `finals_curves` |
| `F_kladder.py` | Fig. 11: accuracy vs number of probes, unaware and aware (App. M) | `kladder_runs`, `kladder_aware_runs` |
| `F_bvp.py` | Fig. 12: probes vs batch size at a fixed compute per step (App. M) | `bvp_measured_runs` |
| `F_equal_passes.py` | Fig. 13: probes at an equal budget of forward passes (App. M) | `kladder_runs` |
| `F3.py` | Fig. 14: iterative vs simultaneous layer probing (App. N) | `seq_sim_curves` |
| `F_lr_robustness.py` | Fig. 15: learning-rate sweeps, unaware and aware (App. O) | `lr_sweep_runs`, `lr_sweep_aware_runs` |
| `tables.py` | Table A.7: selected learning rates | `learning_rates`, `lr_sweep_aware_runs` |
| (by hand) | Table A.6 `tables/tab_hparams.tex`, Table A.4 `tables/tab_timing.tex` | `timing_a100` |

Figures 1, 5, 6 and 7 (gradient alignment at initialisation) are measured directly on the networks rather than
from training runs; `notebooks/gradient_alignment.ipynb` performs this measurement (Fig. 7 with its `kappas`
option).

## Data

One row per run, or per run and epoch. Accuracies are in %. Fashion-MNIST is `FMNIST`, CIFAR-10 is `CIFAR10`. The
rules are `BP`, `NP`, `WP`, `NTWP`, `SZO1` (SZO-1) and `SZOINF` (SZO-∞). `aware` is True for activation-aware runs;
BP has no awareness setting. `experiments/paper_runs.py` prints the `run.py` command of every run listed here (and of the sweeps behind the
simultaneous and probes-vs-batch-size selections).

- `lr_sweep_runs.csv`: learning-rate sweeps with SGD, Adam and SOAP on the validation split (80/20 split of the
  training set), 3 seeds per learning rate. `status` is `complete`, or `failed` when the run diverged and
  was stopped. `val_loss_last10` / `val_acc_last10` are means over the last 10 of 250 epochs. The selection
  rule is `style.select`: the lowest mean last-10 validation loss among learning rates where every seed completed.
- `lr_sweep_aware_runs.csv`: the same sweeps, activation-aware.
- `learning_rates.csv`: the selected learning rate of every unaware (dataset, optimiser, rule).
- `finals_runs.csv`: final runs on the full training set, evaluated on the test set, one row per run;
  `acc_last10` is the mean test accuracy over epochs 241 to 250. SGD has 10 seeds (101 to 110) in both awareness
  settings; Adam and SOAP have 5 seeds, unaware only.
- `finals_curves.csv`: the same runs, test accuracy per epoch.
- `kladder_runs.csv` (the ladder of probe counts K, the paper's n): validation runs with K probes per step, 3 seeds each, at the learning rate selected for
  K = 1. `acc_last10` covers the last 10 of 250 epochs; `acc_equal_passes` is the accuracy at epoch
  500 / (K + 1), rounded (equal forward passes including the clean pass); `acc_equal_budget` is the accuracy at
  epoch 250 / K (not used in the paper).
- `kladder_aware_runs.csv`: the same ladder activation-aware (`acc_last10` only).
- `kappa_curves.csv`: CIFAR-10, per-sample SZO-κ, learning rate 3e-3, 3 seeds, validation accuracy per epoch.
- `seq_sim_curves.csv`: validation curves; iterative uses the K = 1 sweep runs at their selected learning rate,
  simultaneous its own sweep at its own selected learning rate.
- `bvp_measured_runs.csv`: CIFAR-10 CNN, one row per run of 1250 SGD steps (1252 for B = 128: 4 epochs) with n
  probes on a batch of B, B (n + 1) = 256, at the learning rate selected per (rule, n, B), plus BP (B = 128) as a reference. `start` is
  `init` (a fixed random initialisation, seeds 1-3) or `mid3` (that initialisation after 3 epochs of BP, seeds
  4-6); `val_loss0` / `val_acc0` before and `val_loss` / `val_acc` after the steps on the validation split,
  `d_loss` / `d_acc` the change.
- `timing_a100.csv`: per-step time (median over 3 repeats of the mean over epochs 2-3) and peak memory of every
  configuration on one A100, all in one session; source of the time and memory columns of Table A.4.
