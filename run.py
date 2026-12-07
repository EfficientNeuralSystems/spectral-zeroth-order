# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Entry point: one training run, configured with Hydra (conf/). See README.md."""

import os
import shutil
import signal
import socket
import time
import uuid
import json
from datetime import datetime
from pathlib import Path

import hydra
from hydra.utils import get_original_cwd
from omegaconf import OmegaConf, DictConfig
from dotenv import load_dotenv

load_dotenv()

import numpy as np
import psutil
import torch
import wandb

import perturbatorch
import perturbatorch.utils as utils
from perturbatorch.datasets import construct_dataloaders, clean_train_transform
from perturbatorch.optimizers import make_optimizer
from perturbatorch.schedulers import make_scheduler
from perturbatorch.run_state import (
    atomic_json, horizon_only_change, persist_metrics, plain_metrics, run_protocol, source_manifest, write_status,
)


#: Per-epoch scalars from the training steps themselves (for the epoch that
#: ended at a boundary; NaN at epoch 0): running pre-update train accuracy
#: (%), wall-clock seconds per phase (see utils.train) and ms per step.
RUNNING_SCALARS = ("training_acc", "data_seconds", "estimate_seconds",
                   "optimizer_seconds", "other_seconds", "ms_per_step")


def update_summary(logger, values):
    if logger is not None:
        try:
            logger.summary.update(values)
        except Exception as exc:
            print(f"W&B summary update failed; local artifacts remain available: {exc}")


synchronize = utils.synchronize


def check_finals_protocol(config):
    """Refuse model selection on the official test split.

    With training.validation=false the held-out loader is the official test
    set, so best-checkpoint selection on it would select on test. Use a
    validation run for selection, then a fixed-horizon final.
    """
    if config.training.get("validation", True):
        return
    if config.training.get("save_best_model", False):
        raise ValueError("training.save_best_model=true selects on the official test split when "
                         "training.validation=false; select on a validation run instead")


def train_and_evaluate(config, device, train_loader, test_loader, in_shape, out_shape,
                       wandb_logger=None, run_dir=None):
    """Evaluate/save at completed-epoch boundaries, then advance one epoch.

    Epoch zero is the untrained model. Evaluation and checkpoints with epoch e
    both refer to weights after exactly e completed training epochs. A resumed
    boundary is not evaluated twice, preserving loader/random streams.
    """
    check_finals_protocol(config)
    model = perturbatorch.net.construct_net(in_shape, out_shape, config, device)
    optimizer = make_optimizer(model, config.optimizer)
    scheduler = make_scheduler(optimizer, config)
    loss_func = utils.make_loss_func(config.task.loss_func.type, config.task.loss_func.label_smoothing)
    print("Model:\n", model)
    print("Optimizer:\n", optimizer)
    print("Scheduler:\n", scheduler)
    if hasattr(model, "reuse_clean"):
        # learning.layer_schedule.reuse_clean=auto resolves per setup; record which path ran.
        print(f"layer_schedule.reuse_clean resolved to {model.reuse_clean}")
        update_summary(wandb_logger, {"reuse_clean": bool(model.reuse_clean)})
        if run_dir is not None:
            atomic_json(Path(run_dir)/"resolved.json", {"reuse_clean": bool(model.reuse_clean)})

    metrics = utils.init_metric(validation=config.training.validation)
    split = "val" if config.training.validation else "test"
    protocol = run_protocol(config)
    source = source_manifest(Path(__file__).resolve().parent)
    loaders = {"train": train_loader, "eval": test_loader}
    completed, best_acc, best_loss = 0, -float("inf"), float("inf")
    previous_train_seconds, previous_train_loss, previous_samples = 0., float("nan"), 0
    previous_train_peak = float("nan")
    eval_train = bool(config.training.get("eval_train", True))
    previous_running = dict.fromkeys(RUNNING_SCALARS, float("nan"))
    previous_clip = {"steps": 0, "clip_checked": 0, "clip_clipped": 0, "clip_steps": 0}
    previous_lr = float(optimizer.param_groups[0]["lr"])
    skip_boundary = False
    run_id = getattr(getattr(wandb_logger, "run", None), "id", "local")
    resume_from = config.training.get("resume_from")
    checkpoint_dir = config.training.get("checkpoint_dir")
    init_from = config.training.get("init_from")
    if checkpoint_dir is not None:
        if resume_from:
            raise ValueError("training.resume_from and training.checkpoint_dir are exclusive: a chained run "
                             "resumes from checkpoint_dir/latest_model.pt by itself")
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        chained = Path(checkpoint_dir) / "latest_model.pt"
        resume_from = str(chained) if chained.exists() else None
    elif init_from and resume_from:
        raise ValueError("training.init_from starts a new run; it cannot be combined with training.resume_from")
    if init_from and not resume_from:
        parent_epoch = initialize_from(model, optimizer, init_from, device,
                                       with_optimizer=bool(config.training.get("init_optimizer", False)))
        print(f"Initialized from {init_from} (completed epoch {parent_epoch})")
        update_summary(wandb_logger, {"init_from_epoch": parent_epoch})
    if init_from:
        update_summary(wandb_logger, {"init_from": str(init_from)})
    if resume_from:
        payload = torch.load(resume_from, map_location=device, weights_only=False)
        state = payload.get("metadata", {}).get("run_state")
        if state is None or state.get("format") != 1:
            raise ValueError("Resume requires an epoch-boundary checkpoint written by this code (run_state format 1)")
        chain_hint = (f" (chained run in {checkpoint_dir}: continue it with its original configuration and code, or "
                      "start a new chain or a run with training.init_from)") if checkpoint_dir is not None else ""
        if state["protocol"] != protocol:
            if horizon_only_change(state["protocol"], protocol) and \
                    int(config.training.nb_epochs) < int(state["completed_epochs"]):
                raise ValueError(f"training.nb_epochs={config.training.nb_epochs} is below the "
                                 f"{state['completed_epochs']} epochs the checkpoint already completed")
            if horizon_only_change(state["protocol"], protocol):
                print(f"Extending the run from {state['protocol']['training']['nb_epochs']} to "
                      f"{config.training.nb_epochs} epochs")
            else:
                raise ValueError("Resume protocol differs from checkpoint (task/method/optimizer/data/horizon)"
                                 + chain_hint)
        if state["source_sha256"] != source["sha256"]:
            raise ValueError("Resume source differs from checkpoint; restart under the changed code version"
                             + chain_hint)
        if state["environment"] != {key: source[key] for key in ("torch", "python")}:
            raise ValueError("Resume environment differs from checkpoint")
        utils.load_checkpoint(model, resume_from, device=device, optimizer=optimizer,
                              scheduler=scheduler, loaders=loaders, restore_rng=True,
                              sampler=getattr(model, "dist_sampler", None), restore_sampler_state=True)
        completed = state["completed_epochs"]
        for phase, bucket in state["metrics"].items():
            for key, values in bucket.items():
                metrics[phase][key] = list(values)
        best_acc, best_loss = state["best_acc"], state["best_loss"]
        previous_train_seconds = state["train_seconds"]
        previous_train_loss = state["train_loss"]
        previous_samples = state["trained_samples"]
        previous_lr = state["epoch_lr"]
        previous_train_peak = state["train_peak_allocated_mib"]
        previous_clip = dict(state.get("clip", previous_clip))
        previous_running = dict(state.get("running", previous_running))
        skip_boundary = True
        print(f"Resuming after {completed} completed epochs")

    target = int(config.training.nb_epochs)
    status = "running"
    write_status(run_dir, status=status, completed_epochs=completed, target_epochs=target,
                 resume_from=str(resume_from) if resume_from else None, source_sha256=source["sha256"])

    try:
        while True:
            if not skip_boundary:
                synchronize(device)
                eval_start = time.perf_counter()
                if eval_train:  # training.eval_train=false skips this full pass
                    with clean_train_transform(train_loader):
                        utils.update_metrics(model, metrics, device, "train", train_loader, loss_func, completed,
                                             wandb=wandb_logger, num_classes=out_shape)
                utils.update_metrics(model, metrics, device, split, test_loader, loss_func, completed,
                                     wandb=wandb_logger, num_classes=out_shape)
                synchronize(device)
                evaluation_seconds = time.perf_counter() - eval_start
                held_loss = float(metrics[split]["loss"][-1])
                held_acc = float(metrics[split]["acc"][-1])
                if not np.isfinite(held_loss) or (eval_train and not np.isfinite(metrics["train"]["loss"][-1])):
                    raise FloatingPointError(f"Nonfinite evaluation loss at completed epoch {completed}")
                is_best = held_acc > best_acc
                best_acc, best_loss = max(best_acc, held_acc), min(best_loss, held_loss)
                train_str = (f"Train Loss {metrics['train']['loss'][-1]:.4f}, Train Acc {metrics['train']['acc'][-1]:.4f}, "
                             if eval_train else
                             f"Running Train Loss {previous_train_loss:.4f}, "
                             f"Running Train Acc {previous_running['training_acc']:.4f}, ")
                print(f"Epoch {completed}: {train_str}"
                      f"{split.capitalize()} Loss {held_loss:.4f}, {split.capitalize()} Acc {held_acc:.4f}")
                scalars = {"lr": previous_lr, "next_lr": float(optimizer.param_groups[0]["lr"]),
                           "train_seconds": previous_train_seconds, "eval_seconds": evaluation_seconds,
                           "training_loss": previous_train_loss, "trained_samples": previous_samples,
                           **previous_running,
                           "rss_mib": psutil.Process().memory_info().rss / 2**20,
                           "train_peak_allocated_mib": previous_train_peak,
                           "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20
                           if torch.device(device).type == "cuda" else float("nan")}
                # learning.grad_clip rates for that epoch (NaN when off and at epoch 0).
                clip_checked = previous_clip["clip_checked"]
                scalars["clip_tensor_rate"] = (previous_clip["clip_clipped"] / clip_checked
                                               if clip_checked else float("nan"))
                scalars["clip_step_rate"] = (previous_clip["clip_steps"] / previous_clip["steps"]
                                             if clip_checked else float("nan"))
                for key, value in scalars.items():
                    metrics["scalars"][key].append(value)
                update_summary(wandb_logger, {f"best_{split}_acc": best_acc,
                                             f"best_{split}_error": 100.-best_acc,
                                             f"best_{split}_loss": best_loss,
                                             "completed_epochs": completed})
                persist_metrics(config, metrics, run_dir, run_id)
                state = {"format": 1, "completed_epochs": completed, "metrics": plain_metrics(metrics),
                         "protocol": protocol, "source_sha256": source["sha256"],
                         "environment": {key: source[key] for key in ("torch", "python")},
                         "best_acc": best_acc, "best_loss": best_loss,
                         "train_seconds": previous_train_seconds, "train_loss": previous_train_loss,
                         "trained_samples": previous_samples, "epoch_lr": previous_lr}
                state["train_peak_allocated_mib"] = previous_train_peak
                state["clip"] = dict(previous_clip)
                state["running"] = dict(previous_running)
                metadata = {"epoch": completed, f"{split}_acc": held_acc,
                            f"{split}_loss": held_loss, "eval_split": split, "run_state": state}
                if run_dir is not None:
                    if config.training.get("save_best_model", False) and is_best:
                        utils.save_checkpoint(model, str(Path(run_dir)/"best_model.pt"), metadata,
                                              optimizer, scheduler=scheduler, loaders=loaders)
                    if config.training.get("save_latest_model", False):
                        utils.save_checkpoint(model, str(Path(run_dir)/"latest_model.pt"), metadata,
                                              optimizer, scheduler=scheduler, loaders=loaders)
                if checkpoint_dir is not None:
                    # Chained jobs resume from here. The CSVs go first: a job
                    # killed in between then has every row the checkpoint needs
                    # (rows beyond the resumed epoch are dropped on resume).
                    mirror_run_files(run_dir, checkpoint_dir)
                    utils.save_checkpoint(model, str(Path(checkpoint_dir)/"latest_model.pt"), metadata,
                                          optimizer, scheduler=scheduler, loaders=loaders)
                write_status(run_dir, status="running", completed_epochs=completed, target_epochs=target,
                             eval_split=split, best_acc=best_acc, source_sha256=source["sha256"])
            skip_boundary = False
            if completed >= target:
                status = "complete"
                break
            if torch.device(device).type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            previous_lr = float(optimizer.param_groups[0]["lr"])
            synchronize(device)
            start = time.perf_counter()
            stats = utils.train(model, device, train_loader, optimizer, completed+1, loss_func,
                                num_classes=out_shape, abort_loss=config.training.get("abort_loss"))
            synchronize(device)
            previous_train_seconds = time.perf_counter()-start
            previous_train_peak = torch.cuda.max_memory_allocated(device)/2**20 if torch.device(device).type == "cuda" else float("nan")
            previous_train_loss, previous_samples = stats["loss"], stats["samples"]
            previous_clip = {key: stats[key] for key in ("steps", "clip_checked", "clip_clipped", "clip_steps")}
            counted = stats["counted"]
            previous_running = {
                "training_acc": 100. * stats["correct"] / counted if counted else float("nan"),
                **{key: stats[key] for key in ("data_seconds", "estimate_seconds", "optimizer_seconds")},
                "other_seconds": previous_train_seconds - sum(
                    stats[key] for key in ("data_seconds", "estimate_seconds", "optimizer_seconds")),
                "ms_per_step": 1000. * previous_train_seconds / max(stats["steps"], 1),
            }
            scheduler.step()
            completed += 1
    except BaseException as exc:
        persist_metrics(config, metrics, run_dir, run_id)
        status = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
        write_status(run_dir, status=status, completed_epochs=completed, target_epochs=target,
                     error_type=type(exc).__name__, reason=str(exc), source_sha256=source["sha256"])
        update_summary(wandb_logger, {"status": status, "completed_epochs": completed})
        if checkpoint_dir is not None:
            mirror_run_files(run_dir, checkpoint_dir)
            if isinstance(exc, FloatingPointError):
                # Nonfinite values or abort_loss recur on every retry from the
                # same checkpoint: end the chain instead of retraining the epoch.
                write_done(checkpoint_dir, status="failed", completed_epochs=completed, run_dir=str(run_dir),
                           reason=str(exc), protocol=protocol)
        raise

    persist_metrics(config, metrics, run_dir, run_id)
    write_status(run_dir, status=status, completed_epochs=completed, target_epochs=target,
                 eval_split=split, source_sha256=source["sha256"])
    if checkpoint_dir is not None:
        mirror_run_files(run_dir, checkpoint_dir)
        write_done(checkpoint_dir, status=status, completed_epochs=completed, run_dir=str(run_dir),
                   protocol=protocol)
    summary = {"status": status, "completed_epochs": completed,
               f"final_{split}_loss": float(metrics[split]["loss"][-1]),
               f"final_{split}_acc": float(metrics[split]["acc"][-1])}
    update_summary(wandb_logger, summary)
    return metrics


def limited_loader(loader, limit):
    if limit is None:
        return loader
    if int(limit) < 1:
        raise ValueError("Dataset subset limits must be positive or null")
    if hasattr(loader, "limited"):  # GPU-resident data
        return loader.limited(limit)
    dataset = torch.utils.data.Subset(loader.dataset, range(min(int(limit), len(loader.dataset))))
    result = torch.utils.data.DataLoader(dataset, batch_size=loader.batch_size,
                                        shuffle=isinstance(loader.sampler, torch.utils.data.RandomSampler),
                                        num_workers=loader.num_workers, pin_memory=loader.pin_memory,
                                        persistent_workers=loader.persistent_workers, generator=loader.generator,
                                        worker_init_fn=loader.worker_init_fn, collate_fn=loader.collate_fn)
    result.clean_transform = getattr(loader, "clean_transform", None)
    return result


def setup_run(config: DictConfig):
    """Create isolated artifacts, logging and independently seeded data loaders."""
    assert config.task.loss_func.type.lower() in ["cce", "mse"]
    assert config.learning.rule.lower() in ["bp", "wp", "np", "ntwp", "szo1", "szoinf"]
    assert config.optimizer.type.lower() in ["adam", "sgd", "soap"]
    assert config.task.network.type.lower() in ["mlp", "conv"]
    assert config.learning.get("layer_schedule", {}).get("mode", "simultaneous") in ["simultaneous", "sequential"]
    if config.learning.rule.lower() != "bp":
        assert config.learning.noise.scale > 0
    if int(config.training.nb_epochs) < 0:
        raise ValueError("nb_epochs must be nonnegative")
    check_finals_protocol(config)
    torch.set_num_threads(int(config.training.get("cpu_threads", 2)))
    cfg_dict = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    # WANDB_* environment variables (e.g. from .env) override the config when set and non-empty
    common = dict(config=cfg_dict, entity=os.getenv("WANDB_ENTITY") or config.wandb.entity,
                  project=os.getenv("WANDB_PROJECT") or config.wandb.project)
    try:
        wandb.init(**common, mode=os.getenv("WANDB_MODE") or config.wandb.mode)
    except Exception as exc:
        print(f"W&B startup failed; retrying offline: {exc}")
        wandb.init(**common, mode="offline")
    print("Run config:\n", OmegaConf.to_yaml(config))
    wandb.define_metric("epoch")
    source = source_manifest(Path(__file__).resolve().parent)
    wandb.config.update({"git_rev": utils.get_git_commit_hash(), "host": socket.gethostname(),
                        "python_seed": int(config.seed), "source_sha256": source["sha256"]}, allow_val_change=True)
    base_dir = get_original_cwd()
    experiment_name = config.experiment_name or "single_run"
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_id = wandb.run.id if wandb.run else "local"
    run_dir = str(Path(base_dir)/"outputs"/experiment_name/f"{timestamp}__{run_id}__{uuid.uuid4().hex[:8]}")
    Path(run_dir).mkdir(parents=True)
    OmegaConf.save(config, str(Path(run_dir)/"config.yaml"))
    atomic_json(Path(run_dir)/"source_manifest.json", source)
    write_status(run_dir, status="setup", completed_epochs=0)
    try:
        device = utils.get_device(config.device)
        if config.device.lower() == "cuda" and device.type != "cuda":
            raise RuntimeError("CUDA was explicitly requested but is unavailable")
        utils.set_seed(config.seed)
        data = config.get("data", {})
        loader_seed = data.get("loader_seed")
        loader_seed = int(config.seed if loader_seed is None else loader_seed)
        train_loader, test_loader, in_shape, out_shape = construct_dataloaders(
            config.task.dataset, config.training.batch_size, validation=config.training.validation,
            device=device, seed=loader_seed, split_seed=data.get("split_seed", 42),
            dataset_root=data.get("dataset_root", "./datasets"), val_fraction=data.get("val_fraction", .2),
            num_workers=int(config.training.get("num_workers", 4)),
            persistent_workers=False,  # fresh workers every epoch: clean evaluation and exact resume
            gpu_resident=data.get("gpu_resident", False), eval_batch_size=config.training.get("eval_batch_size"))
        train_loader = limited_loader(train_loader, config.training.get("train_limit"))
        test_loader = limited_loader(test_loader, config.training.get("eval_limit"))
    except BaseException as exc:
        write_status(run_dir, status="failed_setup", reason=str(exc), error_type=type(exc).__name__)
        wandb.finish()
        raise
    return device, train_loader, test_loader, in_shape, out_shape, wandb, run_dir, run_id


def finish_run(config: DictConfig, metrics, logger, run_dir, run_id):
    persist_metrics(config, metrics, run_dir, run_id)
    print(f"Results saved in {run_dir}")
    try:
        for name, kind in [("config.yaml", "run-config"), ("metrics.csv", "run-metrics")]:
            artifact = wandb.Artifact(name=f"{kind}-{run_id}", type=kind)
            artifact.add_file(str(Path(run_dir)/name))
            logger.log_artifact(artifact)
    except Exception as exc:
        print(f"Artifact upload failed; local artifacts remain available: {exc}")
    logger.finish()


def initialize_from(model, optimizer, path, device, *, with_optimizer: bool):
    """training.init_from: load another run's weights (and optionally optimizer state) into a new run.

    Adaptive grad-clip histories (``grad_clip_*`` buffers) are not carried
    over: the new run starts its own, and parent and child may differ in
    learning.grad_clip. Optimizer hyperparameters (learning rate etc.) keep
    this run's values. Returns the parent's completed epoch.
    """
    payload = torch.load(path, map_location=device, weights_only=False)
    def is_clip_buffer(key):
        return key.rsplit(".", 1)[-1].startswith("grad_clip_")
    own = model.state_dict()
    state = {k: v for k, v in payload["state_dict"].items() if not is_clip_buffer(k)}
    state.update({k: v for k, v in own.items() if is_clip_buffer(k)})
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(f"training.init_from {path} does not fit this network: missing {list(missing)[:5]}, "
                         f"unexpected {list(unexpected)[:5]}")
    if with_optimizer:
        if "optimizer_state_dict" not in payload:
            raise ValueError(f"training.init_optimizer=true, but {path} holds no optimizer state")
        fresh_groups = [{k: v for k, v in group.items() if k != "params"} for group in optimizer.param_groups]
        try:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        except (ValueError, KeyError) as exc:
            raise ValueError(f"training.init_optimizer: the optimizer state in {path} does not fit this "
                             f"optimizer ({exc}); use the parent's optimizer settings or init_optimizer=false") from exc
        for group, fresh in zip(optimizer.param_groups, fresh_groups):
            group.update(fresh)  # learning rate etc. come from this run's config
    return payload.get("metadata", {}).get("epoch")


def _copy_atomic(source: Path, target: Path) -> None:
    temporary = target.with_name(target.name + f".tmp.{os.getpid()}")
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)


def mirror_run_files(run_dir, checkpoint_dir) -> None:
    """Copy metrics.csv and status.json of the run into the chain's checkpoint folder."""
    if run_dir is None:
        return
    for name in ("metrics.csv", "status.json"):
        source = Path(run_dir) / name
        if source.exists() and source.resolve() != (Path(checkpoint_dir) / name).resolve():
            _copy_atomic(source, Path(checkpoint_dir) / name)


def write_done(checkpoint_dir, **info) -> None:
    """Mark a chain finished (status complete or failed) for the configuration it ran."""
    atomic_json(Path(checkpoint_dir)/"DONE", info)


def chain_finished(config: DictConfig) -> bool:
    """True when training.checkpoint_dir holds a DONE marker for this configuration.

    A chained job then has nothing to do. A DONE from a configuration that
    differs only in a larger nb_epochs of a finished run does not count (the
    run is being extended); any other difference raises.
    """
    checkpoint_dir = config.training.get("checkpoint_dir")
    if checkpoint_dir is None or not (Path(checkpoint_dir) / "DONE").exists():
        return False
    done = Path(checkpoint_dir) / "DONE"
    info = json.loads(done.read_text())
    protocol = run_protocol(config)
    if info.get("protocol") in (None, protocol):
        print(f"{done} exists: the chain already ended ({info.get('status')}, "
              f"{info.get('completed_epochs')} epochs{', ' + info['reason'] if info.get('reason') else ''}).")
        return True
    if info.get("status") == "complete" and horizon_only_change(info["protocol"], protocol) \
            and int(config.training.nb_epochs) > int(info.get("completed_epochs", 0)):
        return False  # extending a finished run: train_and_evaluate resumes from its latest checkpoint
    raise ValueError(f"{done} belongs to a run with a different configuration. Use a new "
                     "training.checkpoint_dir (or training.init_from to start from its weights), or delete the "
                     "folder to rerun it.")


@hydra.main(version_base="1.3", config_path="conf/", config_name="config")
def run(config: DictConfig) -> None:
    if chain_finished(config):
        return
    device, train_loader, test_loader, in_shape, out_shape, logger, run_dir, run_id = setup_run(config)
    metrics = utils.init_metric(validation=config.training.validation)
    try:
        metrics = train_and_evaluate(config, device, train_loader, test_loader,
                                     in_shape, out_shape, logger, run_dir)
    except BaseException as exc:
        path = Path(run_dir)/"status.json"
        previous = json.loads(path.read_text()) if path.exists() else {}
        if previous.get("status") not in {"failed", "interrupted"}:
            write_status(run_dir, status="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed",
                         completed_epochs=previous.get("completed_epochs", 0),
                         reason=str(exc), error_type=type(exc).__name__)
        raise
    finally:
        # Failed training already persisted its completed boundaries. Do not
        # replace them with the caller's initial empty bucket on an exception.
        split = "val" if config.training.validation else "test"
        if metrics[split].get("loss"):
            finish_run(config, metrics, logger, run_dir, run_id)
        else:
            logger.finish()


def request_stop(signum, frame):
    raise KeyboardInterrupt(f"Received signal {signum}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, request_stop)
    run()
