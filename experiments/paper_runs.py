# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Print the run.py command of every training run behind the paper's figures and tables, one per line.

    python experiments/paper_runs.py FAMILY [--root DIR]

FAMILY is one of: calibration, finals, probes, kappa, simultaneous, bvp_selection, bvp, timing, all. Each
command is self-contained (a fresh process per run) and lands in outputs/<experiment_name>/ (see README). Except
for the two learning-rate sweeps whose runs are not in figures/data (simultaneous, bvp_selection), the commands
are read off figures/data/*.csv: every run listed there gets the command that produced it, so the learning rates,
seeds and probe counts are exactly the ones the paper reports. Shared settings (SGD without momentum, batch 128,
250 epochs, sigma 1e-4, one probe, iterative layers, adaptive clipping, activation-unaware, FP32) are the defaults
in conf/.

Not included: the sweeps that selected BP's learning rates (Table A.7 lists the selected rates) and the
full-training runs at a matched compute budget quoted in the text of App. M.

Run the commands with any job runner, e.g. one after another with
`python experiments/paper_runs.py finals | sh`.
"""
import argparse
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "figures" / "data"
TASK = {"FMNIST": "FMNISTMLP", "CIFAR10": "CIFARCNN"}

# Simultaneous schedule (figures/F3.py): every rule has its own learning-rate sweep, unaware, seeds 1-3 except the
# rates in SIMULTANEOUS_SEED1_ONLY (run with seed 1 only: they diverged or were clearly worse there). Only the
# selected runs are in seq_sim_curves.csv, so the grid is listed here.
SIMULTANEOUS_GRID = {
    ("CIFAR10", "NP"): [3e-6, 1e-5, 3e-5, 1e-4, 3e-4],
    ("CIFAR10", "WP"): [3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3],
    ("CIFAR10", "NTWP"): [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3],
    ("CIFAR10", "SZO1"): [3e-5, 1e-4, 3e-4, 1e-3, 3e-3],
    ("CIFAR10", "SZOINF"): [3e-5, 1e-4, 3e-4, 1e-3, 3e-3],
    ("FMNIST", "NP"): [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    ("FMNIST", "WP"): [3e-6, 1e-5, 3e-5, 1e-4, 3e-4],
    ("FMNIST", "NTWP"): [3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3],
    ("FMNIST", "SZO1"): [3e-5, 1e-4, 3e-4, 1e-3, 3e-3],
    ("FMNIST", "SZOINF"): [3e-5, 1e-4, 3e-4, 1e-3, 3e-3],
}
SIMULTANEOUS_SEED1_ONLY = {("CIFAR10", "NP", 1e-4), ("CIFAR10", "NP", 3e-4), ("CIFAR10", "SZO1", 3e-3),
                           ("FMNIST", "SZO1", 1e-3), ("FMNIST", "SZO1", 3e-3), ("FMNIST", "SZOINF", 1e-3),
                           ("FMNIST", "SZOINF", 3e-3), ("FMNIST", "WP", 3e-4)}

# Probes vs batch size (figures/F_bvp.py): each run takes 1250 SGD steps of B images with n probes, B (n + 1) = 256.
# training.train_limit caps the number of training images; beyond the 40000-image training split the run takes
# whole epochs instead (for B = 128: 4 epochs of 313 batches, the last one partial, i.e. 1252 steps).
BVP_STEPS, TRAIN_SPLIT = 1250, 40000
BVP_CELLS = [(1, 128), (3, 64), (15, 16), (63, 4), (255, 1)]
# Learning rates of the selection sweep: each rule's selected SGD rate for CIFAR-10 (Table A.7) times
# {1, 3, 1/3, 10}, extended downward for the B = 4 and B = 1 cells and for five picks at the low edge.
BVP_LR1 = {"NP": 3e-4, "WP": 3e-4, "NTWP": 1e-3, "SZO1": 3e-3, "SZOINF": 3e-3}
BVP_EXTRA = [("SZO1", 1, 128, 3e-4), ("SZOINF", 1, 128, 3e-4), ("SZOINF", 15, 16, 3e-4), ("SZO1", 255, 1, 3e-5),
             ("SZOINF", 255, 1, 3e-5)]


def command(name, dataset, rule, lr, seed, opt="sgd", aware=False, n=1, extra=""):
    cmd = f"python run.py experiment_name={name} task={TASK[dataset]} learning={rule} optimizer={opt} " \
          f"optimizer.fwd_lr={lr:g} seed={seed}"
    if rule != "BP":
        if n != 1:
            cmd += f" learning.noise.num_samples={n}"
        if aware:
            cmd += " learning.noise.estimate_act_fn_grad=true"
    return cmd + (" " + extra if extra else "")


def calibration():
    """Learning-rate sweeps (figures/F_lr_robustness.py, tables.py): validation split, seeds 1-3."""
    for file, aware in (("lr_sweep_runs", False), ("lr_sweep_aware_runs", True)):
        for r in pd.read_csv(DATA / f"{file}.csv").itertuples():
            yield command("calibration", r.dataset, r.rule, r.lr, r.seed, r.opt, aware)


def finals():
    """Test-set runs at the selected learning rate (figures/F2.py, F_optimizers.py, F_curves_optimizers.py,
    F_awareness*.py, tables.py): full training split, seeds 101-110 (SGD) or 101-105 (Adam, SOAP)."""
    for r in pd.read_csv(DATA / "finals_runs.csv").itertuples():
        yield command("finals", r.dataset, r.rule, r.lr, r.seed, r.opt, r.aware, extra="training.validation=false")


def probes():
    """Number of probes per step (figures/F_kladder.py, F_equal_passes.py, F2.py): validation split, seeds 1-3,
    the learning rate selected for n = 1."""
    for file, aware in (("kladder_runs", False), ("kladder_aware_runs", True)):
        for r in pd.read_csv(DATA / f"{file}.csv").itertuples():
            yield command("probes", r.dataset, r.rule, r.lr, r.seed, aware=aware, n=r.K)


def kappa():
    """Spectral exponent (figures/F_kappa_training.py): CIFAR-10, per-sample SZO-kappa, learning rate 3e-3."""
    runs = pd.read_csv(DATA / "kappa_curves.csv")[["kappa", "seed"]].drop_duplicates()
    for r in runs.itertuples():
        yield command("kappa", "CIFAR10", "SZO1", 3e-3, r.seed, extra=f"learning.noise.kappa={r.kappa:g}")


def simultaneous():
    """Simultaneous layer schedule (figures/F3.py): every rule's own sweep, validation split, seeds 1-3. The
    iterative curves of that figure are the n = 1 runs of `calibration`."""
    for (dataset, rule), grid in SIMULTANEOUS_GRID.items():
        for lr in grid:
            for seed in ((1,) if (dataset, rule, lr) in SIMULTANEOUS_SEED1_ONLY else (1, 2, 3)):
                yield command("simultaneous", dataset, rule, lr, seed,
                              extra="learning.layer_schedule.mode=simultaneous")


def _bvp_run(name, start, rule, n, B, lr, seed):
    images = BVP_STEPS * B
    steps = (f"training.nb_epochs=1 training.train_limit={images}" if images <= TRAIN_SPLIT
             else f"training.nb_epochs={images // TRAIN_SPLIT}")
    return command(name, "CIFAR10", rule, lr, seed, n=n,
                   extra=f"training.batch_size={B} {steps} training.init_from={start}/latest_model.pt")


def bvp_selection(root):
    """Learning-rate selection for probes vs batch size (figures/F_bvp.py): from the pretrained start (see `bvp`),
    validation split, seeds 1-3; per (rule, n, B) the rate with the lowest mean validation loss after the steps, among
    rates at which every seed completed, is selected. Needs the two starting points of `bvp`."""
    mid = f"{root}/bvp_mid3"
    for seed in (1, 2, 3):
        for mult in (1, 3, 1 / 3, 10):
            for n, B in BVP_CELLS:
                for rule, lr in BVP_LR1.items():
                    yield _bvp_run("bvp_selection", mid, rule, n, B, lr * mult, seed)
        yield _bvp_run("bvp_selection", mid, "BP", 1, 128, 3e-2, seed)
    for seed in (1, 2, 3):
        for mult in (1 / 10, 1 / 30):
            for n, B in [(63, 4), (255, 1)]:
                for rule, lr in BVP_LR1.items():
                    yield _bvp_run("bvp_selection", mid, rule, n, B, lr * mult, seed)
    for seed in (1, 2, 3):
        for rule, n, B, lr in BVP_EXTRA:
            yield _bvp_run("bvp_selection", mid, rule, n, B, lr, seed)


def bvp(root):
    """Probes vs batch size at a fixed compute per step (figures/F_bvp.py), CIFAR-10, at the rates selected by
    `bvp_selection`. Two starting points: a random initialisation (seed 0, saved by a zero-learning-rate BP run of
    one batch) and that initialisation after 3 epochs of BP. Both are written to ROOT; run the first two lines
    before the others (and before `bvp_selection`)."""
    init, mid = f"{root}/bvp_init", f"{root}/bvp_mid3"
    yield command("bvp_start", "CIFAR10", "BP", 0.0, 0, extra=f"training.nb_epochs=1 training.train_limit=1 "
                  f"training.save_latest_model=true training.checkpoint_dir={init}")
    yield command("bvp_start", "CIFAR10", "BP", 3e-2, 0, extra=f"training.nb_epochs=3 training.save_latest_model=true "
                  f"training.init_from={init}/latest_model.pt training.checkpoint_dir={mid}")
    for r in pd.read_csv(DATA / "bvp_measured_runs.csv").itertuples():
        yield _bvp_run("bvp", init if r.start == "init" else mid, r.rule, r.n, r.B, r.lr, r.seed)


def timing():
    """Per-step time and peak memory (figures/tables/tab_timing.tex, data/timing_a100.csv): every configuration of
    the table for 3 epochs on one A100, 3 repeats, at its selected SGD learning rate. The table reports the median
    over repeats of the mean ms_per_step over epochs 2-3, and train_peak_allocated_mib (both in metrics.csv)."""
    finals = pd.read_csv(DATA / "finals_runs.csv")
    lrs = finals[finals.opt == "sgd"].groupby(["dataset", "rule", "aware"]).lr.first()
    for r in pd.read_csv(DATA / "timing_a100.csv").itertuples():
        lr = lrs[(r.dataset, r.rule, bool(r.aware) and r.rule != "BP")]
        schedule = "" if r.mode == "-" else f"learning.layer_schedule.mode={r.mode} "
        for repeat in range(r.n):
            yield command("timing", r.dataset, r.rule, lr, repeat + 1, aware=bool(r.aware),
                          extra=f"{schedule}training.nb_epochs=3 training.validation=false device=cuda").rstrip()


FAMILIES = {"calibration": calibration, "finals": finals, "probes": probes, "kappa": kappa,
            "simultaneous": simultaneous, "bvp": bvp, "bvp_selection": bvp_selection, "timing": timing}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("family", choices=[*FAMILIES, "all"])
    parser.add_argument("--root", default="checkpoints", help="where bvp keeps its two starting points")
    args = parser.parse_args()
    for name in FAMILIES if args.family == "all" else [args.family]:
        for line in (FAMILIES[name](args.root) if name.startswith("bvp") else FAMILIES[name]()):
            print(line, flush=True)
