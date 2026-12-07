# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Training and evaluation loops, device selection, seeding and loss functions."""

import torch
import numpy as np
import random
from collections import defaultdict
from omegaconf import OmegaConf
import subprocess
import os
import math
import time


def flatten_config(config, prefix=""):
    """
    Flatten OmegaConf config to dict with dotted keys.

    Args:
        config (OmegaConf): The config object to flatten (dict or list).
        prefix (str): Prefix for nested keys.

    Returns:
        dict: Flattened dictionary with dotted keys.
    """
    flat = {}
    if OmegaConf.is_list(config):
        for i, item in enumerate(config):
            full_key = f"{prefix}[{i}]" if prefix else f"[{i}]"
            if OmegaConf.is_config(item):
                flat.update(flatten_config(item, full_key))
            else:
                flat[full_key] = item
    else:
        for key, value in config.items():
            full_key = f"{prefix}.{key}" if prefix else key
            if OmegaConf.is_config(value):
                flat.update(flatten_config(value, full_key))
            elif OmegaConf.is_list(value):
                flat.update(flatten_config(value, full_key))
            else:
                flat[full_key] = value
    return flat


def get_device(device: str = "auto") -> torch.device:
    """Get the device to use for PyTorch operations: CUDA if available (``auto``), else the CPU.

    Apple's MPS backend is not offered: the adaptive clipping and the SZO eigendecompositions need float64,
    which MPS does not support."""
    if device.lower() == "cpu":
        print("Using CPU")
        return torch.device("cpu")
    elif device.lower() == "cuda":
        if torch.cuda.is_available():
            print("Using GPU")
            return torch.device("cuda")
        else:
            print("CUDA not available, using CPU")
            return torch.device("cpu")
    elif device.lower() == "auto":
        if torch.cuda.is_available():
            print("Using GPU")
            return torch.device("cuda")
        else:
            print("Using CPU")
            return torch.device("cpu")
    else:
        raise ValueError(
            f"Device {device} not recognized. Please use 'cpu', 'cuda' or 'auto'."
        )


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """
    Set random seed for reproducibility.

    Args:
        seed (int): Random seed value. Defaults to 42.
        deterministic (bool): Whether to enforce deterministic algorithms. Defaults to False.
    """
    if deterministic:
        torch.use_deterministic_algorithms(True)

    # Reproducibility toggles (CUDNN)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Full float32 on every GPU: TF32 (PyTorch's cuDNN default on Ampere+) rounds away the loss differences the
    # perturbation estimators read from 1e-4 perturbations (see test_set_seed_disables_tf32 in tests/test_runner.py).
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    # Seeding
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def make_loss_func(loss_type: str, label_smoothing: float = 0.0):
    """Create loss function based on config.
    Args:
        loss_type (str): Type of loss function to create.
        label_smoothing (float): Label smoothing parameter for CrossEntropyLoss.

    Returns:
        callable: The created loss function.
    """
    if loss_type.lower() == "cce":
        loss_obj = torch.nn.CrossEntropyLoss(reduction="none", label_smoothing=label_smoothing)
        loss_func = lambda input, target, onehot: loss_obj(input, target)
    elif loss_type.lower() == "mse":
        loss_obj = torch.nn.MSELoss(reduction="none")
        loss_func = lambda input, target, onehot: torch.sum(
            loss_obj(input, onehot * (1 - label_smoothing) + label_smoothing / onehot.shape[-1]), axis=1
        )
    else:
        raise ValueError(f"Unsupported loss function type: {loss_type}")
    return loss_func


def update_metrics(
    model,
    metrics,
    device,
    train_test,
    loader,
    loss_func,
    epoch,
    loud=False,
    wandb=None,
    num_classes=10,
):
    """
    Update metrics dictionary with loss, accuracy, and error for a given dataset split.

    Args:
        model: The neural network model to evaluate.
        metrics (dict): Dictionary to store metrics, with keys like 'train' and 'test'.
        device: PyTorch device (CPU/GPU) for computations.
        train_test (str): Dataset split name ('train' or 'test').
        loader: DataLoader for the dataset split.
        loss_func: Loss function to compute losses.
        epoch (int): Current training epoch for logging.
        loud (bool, optional): Whether to print detailed output. Defaults to False.
        wandb: Weights & Biases logger object. If None, no logging occurs. Defaults to None.
        num_classes (int, optional): Number of output classes. Defaults to 10.

    Returns:
        dict: Updated metrics dictionary with appended loss, accuracy, and error values.
    """
    results = test(model, device, train_test, loader, loud, loss_func, num_classes)
    for metric_name, value in results.items():
        metrics[train_test][metric_name].append(value)
        if wandb is not None:
            try:
                wandb.log({f"{train_test}/{metric_name}": value}, step=epoch)
            except Exception as exc:  # mid-run blip must not kill hours of compute
                print(f"W&B log failed ({exc}); continuing without remote logging.")

    return metrics


def _clip_tracked_parameters(model):
    """Parameters of perturbed layers with learning.grad_clip active."""
    from .learning.clipping import clip_is_active
    params = []
    for layer in getattr(model, "_perturbed_layers", None) or []:
        weight = getattr(layer, "weight", None)
        if weight is None or not clip_is_active(getattr(layer, "grad_clip", 0.0)):
            continue
        params += [p for p in (weight, getattr(layer, "bias", None)) if p is not None]
    return params


def train(
    model,
    device,
    train_loader,
    optimizer,
    epoch,
    loss_func,
    log_interval=100,
    loud=False,
    num_classes=10,
    abort_loss=None,
):
    """Train for one epoch and return per-epoch statistics.

    Clip statistics come from ``apply_grad_clip``'s clip-stat hook, switched
    on for the parameters of layers with learning.grad_clip active (read-only;
    no extra device syncs).

    Returns:
        dict with mean training ``loss``, ``samples``, ``steps`` and the
        grad-clip counts ``clip_checked`` (parameter tensors that went through
        an active clip, summed over steps), ``clip_clipped`` (of those,
        clipped) and ``clip_steps`` (steps with at least one clipped tensor).
        Running train metrics from the pre-update clean outputs of each step
        (``model.last_clean_output``, set by both train_step implementations):
        ``correct`` out of ``counted``
        examples (0 for a model that does not expose its outputs). Wall-clock seconds per phase, summed over the epoch,
        with the device synchronized at the phase boundaries:
        ``data_seconds`` (waiting for the loader, zero_grad and copying to the
        device), ``estimate_seconds`` (``train_step``: BP or the perturbation
        estimate) and ``optimizer_seconds`` (``optimizer.step``). The finiteness
        guards, clip statistics, running-accuracy counts and logging are in
        none of them (run.py records the remainder as ``other_seconds``).
    """
    clip_params = _clip_tracked_parameters(model)
    capture_before = [getattr(p, "_capture_clip_stats", None) for p in clip_params]
    for parameter in clip_params:
        parameter._capture_clip_stats = True
    try:
        return _train_epoch(model, device, train_loader, optimizer, epoch, loss_func, log_interval, loud,
                            num_classes, abort_loss, clip_params)
    finally:
        for parameter, before in zip(clip_params, capture_before):
            parameter._last_clip_stats = None
            if before is None:
                del parameter._capture_clip_stats
                del parameter._last_clip_stats
            else:
                parameter._capture_clip_stats = before


def synchronize(device) -> None:
    """Wait for queued device work so wall-clock timers measure what they claim."""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


class _PhaseTimer:
    """Seconds per training phase. On CUDA, events recorded in the stream (no host sync per step), summed
    once at the end of the epoch; elsewhere wall-clock time after a synchronize."""

    def __init__(self, device):
        self.cuda = torch.device(device).type == "cuda"
        self.device = device
        self.marks = []  # (phase, start, end)

    def now(self):
        if self.cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        synchronize(self.device)
        return time.perf_counter()

    def add(self, phase, start, end):
        self.marks.append((phase, start, end))

    def seconds(self, phases):
        totals = dict.fromkeys(phases, 0.)
        if self.cuda:
            torch.cuda.synchronize(self.device)
        for phase, start, end in self.marks:
            totals[phase] += start.elapsed_time(end) / 1000 if self.cuda else end - start
        return totals


def _first_nonfinite(named_tensors):
    """Name of the first non-finite tensor, or None: one fused device reduction and a single host sync."""
    named_tensors = [(name, t) for name, t in named_tensors if t is not None]
    if not named_tensors:
        return None
    flags = torch.stack([torch.isfinite(t).all() for _, t in named_tensors])
    if bool(flags.all()):
        return None
    return named_tensors[int((~flags).nonzero()[0])][0]


def _train_epoch(model, device, train_loader, optimizer, epoch, loss_func, log_interval, loud,
                 num_classes, abort_loss, clip_params):
    model.train()
    # Accuracy and clip counts accumulate on the device and are read once at the end of the epoch.
    zero = lambda: torch.zeros((), dtype=torch.long, device=device)
    clip_checked, clip_clipped, clip_steps = zero(), zero(), zero()
    loss_sum, count, steps = 0., 0, 0
    correct, counted = zero(), 0
    phases = ("data_seconds", "estimate_seconds", "optimizer_seconds")
    timer = _PhaseTimer(device)
    t_previous = timer.now()
    for batch_idx, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()

        onehots = torch.nn.functional.one_hot(target, num_classes).to(device, non_blocking=True)
        data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
        t_estimate = timer.now()
        timer.add("data_seconds", t_previous, t_estimate)
        loss = model.train_step(data, target, onehots, loss_func)
        pre_loss = loss.item() if torch.is_tensor(loss) else float(loss)
        t_estimated = timer.now()
        timer.add("estimate_seconds", t_estimate, t_estimated)
        output = getattr(model, "last_clean_output", None)
        model.last_clean_output = None  # read once; do not hold device memory across steps
        if output is not None:
            counted += len(target)
            correct += (output.argmax(dim=1) == target).sum()
        if not math.isfinite(pre_loss):
            raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}, batch {batch_idx}: {pre_loss}")
        if abort_loss is not None and pre_loss > abort_loss:
            raise FloatingPointError(f"Training loss exceeded {abort_loss} at epoch {epoch}, batch {batch_idx}: {pre_loss}")
        name = _first_nonfinite((name, parameter.grad) for name, parameter in model.named_parameters())
        if name is not None:
            raise FloatingPointError(f"Nonfinite gradient for {name} at epoch {epoch}, batch {batch_idx}")
        if clip_params:
            clipped_now = zero()
            for parameter in clip_params:
                stats = getattr(parameter, "_last_clip_stats", None)
                if stats is not None and stats["threshold"] is not None:
                    threshold = stats["threshold"]
                    # The adaptive warm-up has an infinite threshold (it does not clip and is not counted)
                    clip_checked += torch.isfinite(torch.as_tensor(threshold, device=device)).long()
                    clipped_now += torch.as_tensor(stats["clipped"], device=device).long()
                parameter._last_clip_stats = None
            clip_clipped += clipped_now
            clip_steps += (clipped_now > 0).long()

        t_optimizer = timer.now()
        optimizer.step()
        t_stepped = timer.now()
        timer.add("optimizer_seconds", t_optimizer, t_stepped)
        name = _first_nonfinite(model.named_parameters())
        if name is not None:
            raise FloatingPointError(f"Nonfinite parameter {name} after epoch {epoch}, batch {batch_idx}")
        loss_sum += pre_loss * len(data)
        count += len(data)
        steps += 1

        if (batch_idx % log_interval == 0) and loud:
            print(
                "Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}".format(
                    epoch,
                    batch_idx * len(data),
                    len(train_loader.dataset),
                    100.0 * batch_idx / len(train_loader),
                    pre_loss,
                )
            )
        t_previous = timer.now()

    seconds = timer.seconds(phases)
    correct = int(correct)
    clip_checked, clip_clipped, clip_steps = int(clip_checked), int(clip_clipped), int(clip_steps)
    return {"loss": loss_sum / max(count, 1), "samples": count, "steps": steps,
            "correct": correct, "counted": counted,
            "clip_checked": clip_checked, "clip_clipped": clip_clipped, "clip_steps": clip_steps,
            **seconds}


def test(
    model, device, train_test, test_loader, loud, loss_func, num_classes=10
):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            onehots = torch.nn.functional.one_hot(target, num_classes).to(device)
            data, target = data.to(device), target.to(device)
            loss, output = model.test_step(data, target, onehots, loss_func)
            test_loss += float(loss) * len(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
        test_loss /= len(test_loader.dataset)

    n = len(test_loader.dataset)
    acc = 100.0 * correct / n

    if loud:
        print(
            "\n{} set: Average loss: {:.6f}, Accuracy: {}/{} ({:.0f}%)\n".format(
                train_test, test_loss, correct, n, acc
            )
        )

    results = {"loss": test_loss, "acc": acc, "error": 100.0 - acc}
    return results


def init_metric(validation: bool = False):
    """Initialize metrics dictionary.

    Args:
        validation (bool): Whether to include validation metrics. Defaults to False.

    Returns:
        dict: The initialized metrics dictionary. Phase metrics use defaultdict(list)
              so new keys are created automatically on first append.
              Scalar metrics (e.g. lr) live under "scalars".
    """
    split = "val" if validation else "test"
    return {
        "scalars": defaultdict(list),
        "train": defaultdict(list),
        split: defaultdict(list),
    }


def conv_layer_shape_change(in_dim, kernel_size, stride, padding, dilation):
    out_dim = int(
        ((in_dim + 2 * padding - dilation * (kernel_size - 1) - 1) / stride) + 1
    )
    return out_dim


def save_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str,
    metadata: dict | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    scheduler=None,
    loaders: dict | None = None,
) -> None:
    """
    Save a model checkpoint to disk, including optional metadata and resume state.

    Args:
        model: The neural network model to save.
        checkpoint_path: The file path where the checkpoint will be saved.
        metadata: Additional information to save with the model (run.py: epoch, held-out metrics and the
            run state for exact resume). Defaults to None.
        optimizer: Optional optimizer whose state_dict is stored for resume.
        scheduler: Optional learning-rate scheduler whose state_dict is stored for resume.
        loaders: Optional ``{name: loader}`` whose shuffle/augmentation generators are stored for resume.
    Returns:
        None
    """
    payload = {
        "state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    payload["rng_state"] = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        payload["rng_state"]["cuda"] = torch.cuda.get_rng_state_all()
    sampler = getattr(model, "dist_sampler", None)
    if sampler is not None and hasattr(sampler, "step_count"):
        payload["sampler_step_count"] = sampler.step_count
        # The noise stream ids by parameter name, in registration order. A key is id(parameter) or
        # (id(parameter), offset) for an extra stream of that parameter (szo1._chunked_noise_times_patches).
        names = {id(p): name for name, p in model.named_parameters()}
        param_ids = []
        for key, value in sampler.param_ids.items():
            pid, offset = key if isinstance(key, tuple) else (key, None)
            if pid not in names:
                raise ValueError("Sampler state contains keys that are not named model parameters")
            param_ids.append((names[pid], offset, value))
        payload["sampler_state"] = {"param_ids": param_ids}
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if loaders is not None:
        if any(getattr(loader, "persistent_workers", False) for loader in loaders.values()):
            raise ValueError("Exact epoch-boundary checkpoints require nonpersistent data-loader workers")
        payload["loader_rng_state"] = {
            name: loader.generator.get_state() for name, loader in loaders.items()
            if getattr(loader, "generator", None) is not None
        }
    temporary = str(checkpoint_path) + f".tmp.{os.getpid()}"
    torch.save(payload, temporary)
    os.replace(temporary, checkpoint_path)


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str,
    device: str | torch.device = "cpu",
    strict: bool = True,
    optimizer: torch.optim.Optimizer | None = None,
    restore_rng: bool = False,
    sampler=None,
    *,
    scheduler=None,
    loaders: dict | None = None,
    restore_sampler_state: bool = False,
) -> dict:
    """
    Load a model checkpoint from disk and update the model's state_dict.

    Args:
        model: The neural network model to load the state_dict into.
        checkpoint_path: The file path from which to load the checkpoint.
        device: Device mapping for loading the checkpoint. Defaults to "cpu".
        strict: Whether to strictly enforce that the keys in state_dict match the model's keys. Defaults to True.
        optimizer: Optional optimizer whose state is restored from
            ``optimizer_state_dict`` when present. Defaults to None.
        restore_rng: Whether to restore torch/numpy/python (+CUDA) RNG states
            stored by :func:`save_checkpoint`. Defaults to False so loading
            weights alone does not change the global random streams.
        sampler: Optional perturbation sampler whose ``step_count`` is restored
            independently of ``restore_rng``. Exact run resume also restores its
            noise stream ids (``restore_sampler_state``).
        scheduler: Optional scheduler restored from ``scheduler_state_dict``.
        loaders: Optional ``{name: loader}`` whose generators are restored from ``loader_rng_state``.
    Returns:
        dict: The metadata associated with the loaded checkpoint.
    """
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["state_dict"], strict=strict)
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if restore_rng and "rng_state" in payload:
        rng = payload["rng_state"]
        if "torch" in rng:
            torch.set_rng_state(rng["torch"].cpu())
        if "numpy" in rng:
            np.random.set_state(rng["numpy"])
        if "python" in rng:
            random.setstate(rng["python"])
        if "cuda" in rng and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in rng["cuda"]])
    if sampler is not None and "sampler_step_count" in payload:
        sampler.step_count = int(payload["sampler_step_count"])
    if restore_sampler_state and sampler is not None:
        if "sampler_state" not in payload:
            raise ValueError("Checkpoint lacks named sampler state for exact run resume")
        parameters = dict(model.named_parameters())
        sampler.param_ids.clear()
        for name, offset, value in payload["sampler_state"]["param_ids"]:
            pid = id(parameters[name])
            sampler.param_ids[pid if offset is None else (pid, offset)] = value
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if loaders is not None:
        if any(getattr(loader, "persistent_workers", False) for loader in loaders.values()):
            raise ValueError("Exact resume requires nonpersistent data-loader workers")
        for name, loader in loaders.items():
            if getattr(loader, "generator", None) is not None:
                loader.generator.set_state(payload["loader_rng_state"][name].cpu())
    return payload.get("metadata", {})


def get_git_commit_hash():
    """
    Get the current Git commit hash (revision) of the repository.

    This function retrieves the SHA-1 hash of the current HEAD commit using
    `git rev-parse HEAD`. This is useful for tracking which version of the code
    was used for experiments, ensuring reproducibility.

    Returns:
        str or None: The full SHA-1 commit hash as a string (e.g., "a1b2c3d4e5f6..."),
                     or None if the command fails (e.g., not in a git repository,
                     git not installed, or other git-related errors).

    Note:
        This function silently handles all exceptions and returns None rather than
        raising errors, making it safe to call in environments where git may not
        be available or properly configured.

    Example:
        >>> commit_hash = get_git_commit_hash()
        >>> print(f"Current commit: {commit_hash}")
        Current commit: 9fceb02d0ae598e95dc970b74767f19372d61af8
    """
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
    except Exception as e:
        print(f"Warning: Could not get git commit hash: {e}")
        return None
