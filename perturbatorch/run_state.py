# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Atomic run artifacts and epoch-boundary protocol validation."""
import hashlib
import json
import os
from pathlib import Path
import platform

from omegaconf import OmegaConf
import pandas as pd
import torch


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_manifest(root):
    root = Path(root)
    files = [root / "run.py", root / "uv.lock", *sorted((root / "perturbatorch").rglob("*.py")),
             *sorted((root / "conf").rglob("*.yaml"))]
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in files if p.is_file()}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {"sha256": digest, "files": hashes, "torch": str(torch.__version__),
            "python": platform.python_version()}


def run_protocol(config):
    full = OmegaConf.to_container(config, resolve=True)
    operational = {"resume_from", "save_latest_model", "save_best_model", "cpu_threads", "checkpoint_dir"}
    training = {k: v for k, v in full["training"].items() if k not in operational}
    protocol = {k: full[k] for k in ("task", "learning", "optimizer", "scheduler", "seed") if k in full}
    if "data" in full:
        # Where the files live may change between chained jobs (e.g. a per-job $TMPDIR copy).
        protocol["data"] = {k: v for k, v in full["data"].items() if k != "dataset_root"}
    return protocol | {"training": training}


def horizon_only_change(saved, current) -> bool:
    """True when two run protocols differ only in training.nb_epochs (extending or shortening a run)."""
    def without_horizon(protocol):
        protocol = dict(protocol)
        protocol["training"] = {k: v for k, v in protocol["training"].items() if k != "nb_epochs"}
        return protocol
    return saved != current and without_horizon(saved) == without_horizon(current)


def plain_metrics(metrics):
    return {phase: {name: list(values) for name, values in bucket.items()}
            for phase, bucket in metrics.items()}


def metrics_frame(config, metrics, run_id):
    from .utils import flatten_config
    # Phases that were never evaluated (train with training.eval_train=false) have no rows.
    phases = [p for p in metrics if p != "scalars" and metrics[p].get("loss")]
    count = min((len(metrics[p]["loss"]) for p in phases), default=0)
    flat_config = flatten_config(config)
    rows = []
    for epoch in range(count):
        row = {"epoch": epoch, "wandb_run_id": run_id, **flat_config}
        for name, values in metrics["scalars"].items():
            row[name] = values[epoch] if epoch < len(values) else float("nan")
        for phase in phases:
            for name, values in metrics[phase].items():
                row[f"{phase}_{name}"] = values[epoch] if epoch < len(values) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["epoch", "wandb_run_id"])


def persist_metrics(config, metrics, run_dir, run_id):
    if run_dir is None:
        return
    path = Path(run_dir) / "metrics.csv"
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    metrics_frame(config, metrics, run_id).to_csv(temporary, index=False)
    temporary.replace(path)


def write_status(run_dir, **status):
    if run_dir is not None:
        atomic_json(Path(run_dir) / "status.json", status)
