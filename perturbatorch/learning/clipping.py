# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Gradient clipping shared by every perturbation rule (learning.grad_clip: adaptive or 0 = off)."""

import math
import torch
import torch.nn as nn


def _is_adaptive(clip):
    return isinstance(clip, str) and clip.lower() == "adaptive"


def clip_is_active(clip):
    """Whether learning.grad_clip clips at all (0.0 / "0.0" mean off)."""
    return not (clip == 0.0 or clip == "0.0")


def enable_adaptive_clip(layer, factor=5.0, warmup=50, window=100) -> None:
    """Give ``layer``'s weight and bias the history for learning.grad_clip=adaptive.

    Registers per-parameter buffers ``grad_clip_norms_<name>`` (the last
    ``window`` pre-clip norms, a ring) and ``grad_clip_count_<name>`` (norms
    seen), so the history is checkpointed with the model and restored by
    buffer snapshots. See :func:`apply_grad_clip`.
    """
    factor, warmup, window = float(factor), int(warmup), int(window)
    if not (math.isfinite(factor) and factor > 0):
        raise ValueError(f"learning.grad_clip_adaptive_factor must be positive, got {factor}")
    if warmup < 0:
        raise ValueError(f"learning.grad_clip_adaptive_warmup must be >= 0, got {warmup}")
    if window < 1:
        raise ValueError(f"learning.grad_clip_adaptive_window must be >= 1, got {window}")
    for name in ("weight", "bias"):
        parameter = getattr(layer, name, None)
        if not isinstance(parameter, nn.Parameter):
            continue
        layer.register_buffer(f"grad_clip_norms_{name}", torch.zeros(window, dtype=torch.float64))
        layer.register_buffer(f"grad_clip_count_{name}", torch.zeros((), dtype=torch.long))
        parameter._adaptive_clip = (layer, name, factor, warmup)


def _adaptive_threshold(parameter, pre_norm):
    """factor x lower median of the previous ``window`` norms (+inf in warm-up or when that median is 0),
    then record ``pre_norm`` if finite. Everything stays on the device: no host sync."""
    state = getattr(parameter, "_adaptive_clip", None)
    if state is None:
        raise ValueError("learning.grad_clip=adaptive needs enable_adaptive_clip on the layer "
                         "(construct the network with grad_clip=adaptive)")
    layer, name, factor, warmup = state
    norms = getattr(layer, f"grad_clip_norms_{name}")
    count = getattr(layer, f"grad_clip_count_{name}")
    if norms.device != pre_norm.device:  # buffers registered after the model moved: follow the gradients
        setattr(layer, f"grad_clip_norms_{name}", norms.to(pre_norm.device))
        setattr(layer, f"grad_clip_count_{name}", count.to(pre_norm.device))
        norms, count = getattr(layer, f"grad_clip_norms_{name}"), getattr(layer, f"grad_clip_count_{name}")
    n = norms.numel()
    # Lower median of the first min(count, n) entries: sort with the unused tail at +inf and take
    # element (k - 1) // 2, which is what Tensor.median returns for k entries.
    k = torch.clamp(count, max=n)
    filled = torch.arange(n, device=norms.device) < k
    ordered = torch.where(filled, norms, torch.full_like(norms, math.inf)).sort().values
    median = ordered.gather(0, torch.clamp((k - 1) // 2, min=0).view(1))[0]
    valid = (count >= max(warmup, 1)) & (median > 0)
    threshold = torch.where(valid, factor * median, torch.full_like(median, math.inf))
    finite = torch.isfinite(pre_norm)
    slot = (count % n).view(1)
    norms.scatter_(0, slot, torch.where(finite, pre_norm.to(norms.dtype), norms.gather(0, slot)[0]).view(1))
    count += finite.to(count.dtype)
    return threshold


def apply_grad_clip(parameter: torch.Tensor, clip) -> tuple:
    """Clip parameter.grad in-place by norm. Returns (threshold, pre_norm, was_clipped).
    Returns (None, None, False) when clipping is off or grad is None.

    clip=0.0: off; 'adaptive': factor x the lower median of this tensor's previous ``window``
    pre-clip norms, from the ``warmup``-th norm on (see enable_adaptive_clip);
    its threshold is +inf (no clipping) during the warm-up.
    The lower median is one of the recorded norms, so scaling every estimate
    by a power of two clips exactly the same steps.

    pre_norm, the adaptive threshold and was_clipped are device tensors: nothing here waits for the
    device, so clipping costs no host sync (read them with float() / bool() only where needed).
    """
    capture = getattr(parameter, "_capture_clip_stats", False) and parameter.grad is not None
    if parameter.grad is None or not clip_is_active(clip):
        if capture:
            parameter._last_clip_stats = {"pre_norm": parameter.grad.norm(), "threshold": None, "clipped": False}
        return None, None, False

    pre_norm = parameter.grad.norm()
    threshold = _adaptive_threshold(parameter, pre_norm.double())
    clipped = pre_norm.double() > threshold
    scale = torch.where(clipped, threshold / pre_norm.double(), torch.ones_like(threshold))
    if capture:
        parameter._last_clip_stats = {"pre_norm": pre_norm, "threshold": threshold, "clipped": clipped}
    parameter.grad.mul_(scale.to(parameter.grad.dtype))
    return threshold, pre_norm, clipped
