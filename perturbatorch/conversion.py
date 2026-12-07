# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Convert a network's nn.Linear / nn.Conv2d layers into the perturbed layers of a learning rule
(:func:`convert_model`)."""

import torch
from torch.nn import Module

from .learning.clipping import _is_adaptive, clip_is_active, enable_adaptive_clip
from .learning.np import NPLinear, NPConv2d
from .learning.wp import WPLinear, WPConv2d
from .learning.szo1 import SZO1Linear, SZO1Conv2d
from .learning.ntwp import NTWPLinear, NTWPConv2d
from .learning.szoinf import INPUT_SELECTIONS, SZOInfLinear, SZOInfConv2d
from .activation import ActivationLayer
from .maxpool import MaxPoolConvLayer
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .dist_samplers import NormalDistSampler


def convert_linear_layer(layer: torch.nn.Linear, method: str, **noise_kwargs) -> Module:
    """
    Converts a linear layer to the specified method.

    :param layer: the linear layer to convert
    :param method: the method to convert to
    :param noise_kwargs: the noise configuration

    :return: the converted layer
    """

    # get the arguments for the new layer
    kwargs = {
        "in_features": layer.in_features,
        "out_features": layer.out_features,
        "bias": layer.bias is not None,
    }
    kwargs.update(noise_kwargs)

    # choose the new layer class
    method_lower = method.lower()
    if method_lower == "np":
        new_layer_class = NPLinear
    elif method_lower == "szoinf":
        new_layer_class = SZOInfLinear
    elif method_lower == "wp":
        new_layer_class = WPLinear
    elif method_lower == "szo1":
        new_layer_class = SZO1Linear
    elif method_lower == "ntwp":
        new_layer_class = NTWPLinear
    else:
        raise ValueError("Invalid method")

    # make new layer instance
    new_layer = new_layer_class(**kwargs).to(layer.weight.device)
    new_layer.weight.data = layer.weight.data
    if layer.bias is not None:
        new_layer.bias.data = layer.bias.data

    return new_layer


def convert_conv2d_layer(
    layer: torch.nn.Conv2d,
    method: str,
    **noise_kwargs,
) -> Module:
    """
    Converts a Conv2d layer to the specified method.

    :param layer: the Conv2d layer to convert
    :param method: the method to convert to
    :param noise_kwargs: the noise configuration

    :return: the converted layer
    """

    # get the arguments for the new layer
    kwargs = {
        "in_channels": layer.in_channels,
        "out_channels": layer.out_channels,
        "kernel_size": layer.kernel_size,
        "stride": layer.stride,
        "padding": layer.padding,
        "dilation": layer.dilation,
        "groups": layer.groups,
        "bias": layer.bias is not None,
    }
    kwargs.update(noise_kwargs)

    # create the new layer
    method_lower = method.lower()
    if method_lower == "np":
        new_layer_class = NPConv2d
    elif method_lower == "szoinf":
        new_layer_class = SZOInfConv2d
    elif method_lower == "wp":
        new_layer_class = WPConv2d
    elif method_lower == "szo1":
        new_layer_class = SZO1Conv2d
    elif method_lower == "ntwp":
        new_layer_class = NTWPConv2d
    else:
        raise ValueError("Invalid method")

    # make new layer instance
    new_layer = new_layer_class(**kwargs).to(layer.weight.device)
    new_layer.weight.data = layer.weight.data
    if layer.bias is not None:
        new_layer.bias.data = layer.bias.data

    return new_layer


#: Rules whose layers inherit the NPLinear/NPConv2d update, which reads the
#: node-space eligibility ``output_diff`` through ``np._node_output_diff`` and
#: weights it by the awareness weight ``w = s**2`` (``layer.awareness``, including the
#: max-pool mask).
NODE_ELIGIBILITY_RULES = frozenset({"np", "ntwp"})


#: Rules with a weight-space readout: estimate_act_fn_grad weights each loss
#: differential per (example, output channel) by the awareness weight ``w = s**2``
#: before the update is aggregated (learning/output_side.py).
SLOPE_READOUT_RULES = frozenset({"wp", "szoinf", "szo1"})

def check_act_fn_grad_support(method: str, noise_config) -> None:
    """Refuse ``estimate_act_fn_grad`` for rules that would ignore it.

    ``estimate_act_fn_grad`` uses the clean activation slope in the readout:
    node-space rules weight their node credit, WP / SZO1 / SZOINF weight their loss
    differentials per channel (both by ``w = s**2``). BP has neither, so the flag
    would be silently inert.
    """
    noise_config = noise_config if noise_config is not None else {}
    if noise_config.get("estimate_act_fn_grad", False) and \
            method.lower() not in NODE_ELIGIBILITY_RULES | SLOPE_READOUT_RULES:
        raise ValueError(
            f"learning.noise.estimate_act_fn_grad=true is not supported for rule "
            f"{method.upper()}: only rules with a node-space eligibility "
            f"(NP, NTWP) or a weight-space readout (WP, SZO1, SZOINF) use it. "
            f"Set estimate_act_fn_grad=false."
        )


def convert_model(
    model: Module,
    method: str,
    noise_config: dict,
    dist_sampler: "NormalDistSampler",
    grad_clip=0.0,
    input_selection: str = "energy_weighted_mean",
    batch_mode: bool | None = None,
    grad_clip_adaptive: dict | None = None,
) -> Module:
    """
    Converts the given model to the target method.

    :param model: the model to convert
    :param method: the target method to convert to
    :param noise_config: the noise configuration
    :param dist_sampler: the distribution sampler
    :param grad_clip: "adaptive" or 0 (off)
    :param input_selection: SZOINF's representative input a* (szoinf.INPUT_SELECTIONS)
    :param batch_mode: per-element perturbations (NP, WP, SZO1, SZOINF); None keeps each layer's default
    :param grad_clip_adaptive: factor / warmup / window for grad_clip="adaptive"

    :return: the converted model
    """

    assert method.lower() in [
        "np",
        "szoinf",
        "wp",
        "szo1",
        "ntwp",
    ], "Invalid target method"
    check_act_fn_grad_support(method, noise_config)
    act_aware = noise_config["estimate_act_fn_grad"]
    slope_readout = act_aware and method.lower() in SLOPE_READOUT_RULES
    # The wrapper hands over w = s**2 after every forward for both kinds of readout.
    hand_over = act_aware and method.lower() in NODE_ELIGIBILITY_RULES | SLOPE_READOUT_RULES
    if clip_is_active(grad_clip) and not _is_adaptive(grad_clip):
        raise ValueError(f"learning.grad_clip must be 'adaptive' or 0 (off), got {grad_clip!r}")
    if method.lower() == "szoinf" and input_selection not in INPUT_SELECTIONS:
        raise ValueError(f"learning.input_selection must be one of {INPUT_SELECTIONS}, got {input_selection!r}")

    valid_layers = (torch.nn.Linear, torch.nn.Conv2d)

    noise_kwargs = {
        "dist_sampler": dist_sampler,
    }
    if method.lower() == "szo1":
        noise_kwargs["kappa"] = float(noise_config.get("kappa", 1.0))

    # Methods whose layer constructors accept ``batch_mode``: an independent
    # perturbation per batch element. WP draws a dense dW_b; SZO1 conv shapes
    # each element by its own patch Gramian, and SZO1 linear (rank-one C_b) is
    # built as SZOINF batch_mode (see the Linear branch). NTWP has no per-element
    # mode: batch_mode is accepted and ignored (its layers keep shared noise).
    _supports_batch_mode = {"np", "szoinf", "szo1", "wp"}

    # iterate through all the children of the model
    for child_name, child in model.named_children():
        # check if the child has children
        if len(list(child.children())) > 0:
            # recursively convert the child
            convert_model(
                child,
                method,
                noise_config,
                dist_sampler,
                grad_clip,
                input_selection,
                batch_mode,
                grad_clip_adaptive,
            )
        # check if the child is a valid layer
        if isinstance(child, valid_layers):
            layer_kwargs = dict(noise_kwargs)
            if batch_mode is not None and method.lower() in _supports_batch_mode:
                layer_kwargs["batch_mode"] = batch_mode
            # convert the layer to the target method
            if isinstance(child, torch.nn.Linear) and batch_mode and method.lower() == "szo1":
                # A linear element's C_b = x_b x_b^T is rank one, so for every kappa
                # Phi C_b^{kappa/2} / Tr(C_b^kappa)^{1/2} = (Phi x̂_b) x̂_b^T: exactly
                # SZOINF's per-element probe. Build that layer rather than a
                # costlier duplicate (it draws k_out noise, not a dense Phi).
                new_layer = convert_linear_layer(
                    child, "szoinf", dist_sampler=dist_sampler, batch_mode=True
                )
            elif isinstance(child, torch.nn.Linear):
                new_layer = convert_linear_layer(child, method, **layer_kwargs)
            elif isinstance(child, torch.nn.Conv2d):
                new_layer = convert_conv2d_layer(child, method, **layer_kwargs)
            new_layer.grad_clip = grad_clip
            if _is_adaptive(grad_clip):
                enable_adaptive_clip(new_layer, **(grad_clip_adaptive or {}))
            new_layer.act_readout = slope_readout
            new_layer.input_selection = input_selection
            new_layer.active = True
            setattr(model, child_name, new_layer)
        if isinstance(child, ActivationLayer):
            child.estimate_act_fn_grad = hand_over
        if isinstance(child, MaxPoolConvLayer):
            child.estimate_act_fn_grad = hand_over

    return model
