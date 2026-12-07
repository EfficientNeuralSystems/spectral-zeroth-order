# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Activation layers and activation awareness (learning.noise.estimate_act_fn_grad): the slope of the
nonlinearity after a perturbed layer is handed back to that layer to weight its credit per unit."""

import torch


def _num_samples(layer: torch.nn.Module) -> int:
    if hasattr(layer, "dist_sampler"):
        return layer.dist_sampler.num_samples
    return layer.layer.dist_sampler.num_samples


def _is_active(layer: torch.nn.Module) -> bool:
    """Active flag of a perturbed layer, or of the layer inside a wrapper such as MaxPoolConvLayer."""
    if hasattr(layer, "active"):
        return layer.active
    return getattr(getattr(layer, "layer", None), "active", True)


def awareness_weight(slope: torch.Tensor) -> torch.Tensor:
    """Per-unit awareness weight from a slope map ``(1 or K, B, *unit_shape)``.

    ``w = s**2``, the variance of the pre-activation gradient under an i.i.d. prior on the
    post-activation gradient (``g_y = s * g_h``), the per-unit weight that maximises the expected
    one-step decrease; non-negative for any activation (no sign flips for GELU / SiLU / Mish) and an
    exact 0/1 mask for ReLU and max-pooling.
    """
    return slope.pow(2)


def local_slope(post_map, clean_output: torch.Tensor) -> torch.Tensor:
    """Clean slope of ``post_map`` at each unit of ``clean_output``, as ``J^T 1``.

    This is the per-unit derivative whenever each unit feeds at most one output
    of ``post_map``: elementwise activations and affine maps, non-overlapping max-pooling.
    """
    with torch.enable_grad():
        y = clean_output.detach().requires_grad_(True)
        (slope,) = torch.autograd.grad(post_map(y.clone()).sum(), y)
    return slope


def _aware_target(layer):
    """The perturbed layer a wrapper hands the awareness weight to, and a max-pool between them (or ``None``)."""
    if hasattr(layer, "receive_awareness"):
        return layer, None
    inner = getattr(layer, "layer", None)  # MaxPoolConvLayer
    if inner is not None and hasattr(inner, "receive_awareness"):
        return inner, layer.maxpool
    return None, None


class ActivationLayer(torch.nn.Module):
    def __init__(
        self,
        layer: torch.nn.Module,
        activation_function: torch.nn.Module | None = None,
        estimate_act_fn_grad: bool = False,
    ):
        super(ActivationLayer, self).__init__()
        self.layer = layer
        self.activation_function = activation_function
        self.estimate_act_fn_grad = estimate_act_fn_grad
        if self.activation_function is None:
            self.estimate_act_fn_grad = False

    def estimate_grad(self, output):
        """Hand the perturbed layer its awareness weight ``s**2``, ``(1 or K, B, *unit_shape)``.

        ``s`` is the activation's derivative at the clean output. Behind a max-pool the
        clean pooled slope is routed back through each noisy row's own pool indices
        (MaxPoolConvLayer.pooled_slope): a probe that changes a window's winner is
        credited to the unit it actually passed through.
        """
        target, maxpool = _aware_target(self.layer)
        if target is None:
            return
        if maxpool is None:
            clean = output[: len(output) // (_num_samples(self.layer) + 1)]
            slope = local_slope(self.activation_function, clean).unsqueeze(0)
            target.receive_awareness(awareness_weight(slope))
        else:
            slope = self.layer.pooled_slope(self.activation_function)
            target.receive_awareness(awareness_weight(slope))

    def forward(self, x):
        output = self.layer(x)
        if self.activation_function is not None:
            act_output = self.activation_function(output)
            # Only the active layer's update reads the slope; inactive layers
            # may see other row counts (layer_schedule.reuse_clean).
            if self.training and self.estimate_act_fn_grad and _is_active(self.layer):
                self.estimate_grad(output)
            return act_output
        return output

    def __repr__(self):
        return f"ActivationLayer(layer={self.layer}, activation_function={self.activation_function})"

    def __str__(self):
        return self.__repr__()
