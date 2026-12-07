# Spectral zeroth-order learning (SZO-κ)

Code for the NeurIPS 2026 paper

> **An Educated Guess: Deriving Statistically Aligned Gradient Estimates for Zeroth-Order Optimisation**<br>
> Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad<br>
> Donders Institute for Brain, Cognition and Behaviour, Radboud University, Nijmegen<br>
> [arXiv:2611.08712](https://arxiv.org/abs/2611.08712) · [OpenReview](https://openreview.net/forum?id=kMdijHwnR7)

This repository is a fixed snapshot of the code, configurations and per-run data behind the paper's experiments.
It is archived as published and will not be developed further.

```bibtex
@inproceedings{huebotter2026educated,
  title     = {An Educated Guess: Deriving Statistically Aligned Gradient Estimates for Zeroth-Order Optimisation},
  author    = {H{\"u}botter, Justus F. and Thill, Serge and van Gerven, Marcel and Ahmad, Nasir},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {39},
  year      = {2026}
}
```

## What is here

| Path | Contents |
|---|---|
| `perturbatorch/` | The learning rules, networks, data loading and training loop |
| `run.py`, `conf/` | Entry point and its [Hydra](https://hydra.cc) configuration |
| `experiments/paper_runs.py` | Prints the `run.py` command of every training run behind the figures and tables |
| `figures/` | Scripts and per-run data that draw the training-result figures and tables (see `figures/README.md`) |
| `notebooks/gradient_alignment.ipynb` | Alignment of each rule's one-step estimate with the backpropagation gradient |
| `tests/` | Unit and end-to-end tests (`uv run pytest`) |

## Installation

The environment is managed with [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs
Python 3.12 and the exact dependency versions pinned in `uv.lock`:

```bash
git clone https://github.com/EfficientNeuralSystems/spectral-zeroth-order.git
cd spectral-zeroth-order
uv sync              # creates .venv
uv run pytest -q     # about a minute on a laptop CPU
```

The commands below run in this environment through `uv run`; after `source .venv/bin/activate` the prefix can be
dropped.

On Linux, PyTorch is installed from the CUDA 12.8 wheel index; elsewhere from PyPI. The experiments in the paper
ran on NVIDIA A100 and Quadro RTX 6000 GPUs in FP32 (TF32 off). On machines without CUDA, everything runs on the
CPU (slowly); Apple's MPS backend is not supported because parts of the estimators need float64.

Fashion-MNIST and CIFAR-10 are downloaded by torchvision into `./datasets` on first use (`data.dataset_root`).

## Methods and their names in the code

| Paper | `learning=` | Notes |
|---|---|---|
| Backpropagation (BP) | `BP` | |
| Node perturbation (NP) | `NP` | |
| Weight perturbation (WP, SZO-0) | `WP` | |
| Node through weight perturbation (NTWP) | `NTWP` | |
| SZO-κ | `SZO1` | κ = 1 by default; any κ ≥ 0 with `learning.noise.kappa=<κ>` |
| SZO-∞ | `SZOINF` | |

Settings that the paper varies:

| Paper | Config | Default (paper) |
|---|---|---|
| probes per step n | `learning.noise.num_samples` | 1 |
| perturbation scale | `learning.noise.scale` | 1e-4 |
| per-sample / per-batch credit | `learning.batch_mode` (NP, WP, SZO1, SZOINF), `learning.credit` (NP, NTWP: `native` / `batch_scalar`) | per-sample, except WP |
| iterative / simultaneous probing | `learning.layer_schedule.mode` (`sequential` / `simultaneous`) | `sequential` |
| activation-aware probing | `learning.noise.estimate_act_fn_grad` | `false` |
| adaptive gradient clipping | `learning.grad_clip` (`adaptive` / `0`) | `adaptive` (perturbation rules) |
| network and data | `task=FMNISTMLP` (MLP 784-500-10) / `task=CIFARCNN` (CNN, 5 conv layers + linear readout) | `CIFARCNN` |
| optimiser | `optimizer=sgd` / `adam` / `soap`, learning rate `optimizer.fwd_lr` | SGD without momentum |
| held-out split | `training.validation` (`true`: 80/20 split of the training set; `false`: full training set, test set) | `true` |

The defaults in `conf/` are the paper's shared recipe: batch 128, 250 epochs, constant learning rate, no weight
decay, cross-entropy with label smoothing 0.1. SOAP is the implementation of
[Vyas et al.](https://github.com/nikhilvyas/SOAP), included unchanged in `perturbatorch/optimizers/soap.py` under
its MIT licence.

## Running

One run, for example SZO-1 on the CIFAR-10 CNN at its selected learning rate, evaluated on the test set:

```bash
uv run python run.py task=CIFARCNN learning=SZO1 optimizer=sgd optimizer.fwd_lr=3e-3 seed=101 training.validation=false
```

Each run writes `outputs/<experiment_name>/<timestamp>__<run id>/` with `config.yaml` (and its resolved form
`resolved.json`), `metrics.csv` (one row per epoch: losses, accuracies, learning rate, time per step, peak memory,
clipping rates), `status.json`, `source_manifest.json` (hashes of the code that ran) and, if requested, checkpoints (`training.save_latest_model`, `training.save_best_model`). `training.checkpoint_dir=<dir>`
makes a run resumable across jobs: it saves every epoch and continues from there when started again with the same
configuration. `uv run python aggregate.py <experiment_name>` concatenates the `metrics.csv` files of an experiment.
Hydra also writes its own record of each launch to `outputs/<date>/<time>/.hydra/`.

Logging to [Weights & Biases](https://wandb.ai) is off by default; enable it with `wandb.mode=online`
(and `wandb.entity=<you>`), or with the variables in `.env.example`.

## Reproducing the paper

`experiments/paper_runs.py` prints one `run.py` command per training run, with the exact learning rates, seeds and
probe counts behind each figure (it reads them from `figures/data/`). Not included are the sweeps that selected
BP's learning rates (Table A.7 lists the selected rates) and the compute-matched full-training runs quoted in the
text of App. M.

```bash
uv run python experiments/paper_runs.py calibration    # learning-rate sweeps, validation split (Fig. 15, Table A.7)
uv run python experiments/paper_runs.py finals         # test-set runs at the selected rates (Figs. 2-4, 9, 10)
uv run python experiments/paper_runs.py probes         # number of probes per step (Figs. 2, 11, 13)
uv run python experiments/paper_runs.py kappa          # SZO-κ over κ (Fig. 8)
uv run python experiments/paper_runs.py simultaneous   # simultaneous probing (Fig. 14)
uv run python experiments/paper_runs.py bvp            # probes vs batch size at a fixed compute per step (Fig. 12)
uv run python experiments/paper_runs.py bvp_selection  # its learning-rate selection (after the first two bvp lines)
uv run python experiments/paper_runs.py timing         # time and memory per step (Table A.4)
```

Run the commands with any scheduler, in the environment above (with `.venv` activated, `... | sh` runs them one
after another); each is independent, except that the first two lines of `bvp` create the starting points of the other `bvp` and `bvp_selection` runs. The full set
is about 2,400 runs, most of 250 epochs. A CIFAR-10 run with one probe takes 1 to 2.5 hours on an A100; more
probes take longer, and per-sample SZO-κ at non-integer κ (a float64 eigendecomposition per example) takes days.

The figures and tables are drawn from the per-run data in `figures/data/`, which was collected from these runs:

```bash
cd figures && PYTHON=../.venv/bin/python sh make_all.sh
```

The gradient-alignment figures (Figs. 1, 5, 6 and 7) compare one-step estimates at initialisation with the
backpropagation gradient; `notebooks/gradient_alignment.ipynb` performs this measurement.

## Licence

Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad. Released under the MIT licence
(see `LICENSE`). `perturbatorch/optimizers/soap.py` is copyright (c) 2024 Nikhil Vyas, also MIT.
