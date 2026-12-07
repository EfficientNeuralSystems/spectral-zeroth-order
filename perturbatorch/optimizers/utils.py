# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Build the optimiser from the configuration (optimizer=sgd / adam / soap)."""

import torch
from omegaconf import DictConfig


# Helper: separate params with and without weight decay
def separate_decay_params(model, weight_decay: float = 0.0):
    """
    Split parameters into two groups:
      - decay: weights (no biases, no norm parameters)
      - no_decay: biases, norm parameters, and any 1D tensors
    """

    if weight_decay == 0.0:
        return [{"params": model.parameters(), "weight_decay": 0.0}]

    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        is_bias = name.endswith(".bias")
        # Name tokens of normalisation layers (the paper's networks have none)
        is_norm = any(
            tok in name.lower()
            for tok in ["layernorm", "batchnorm", "groupnorm", "ln", "bn", "gn", "norm"]
        )

        if is_bias or is_norm or param.ndim == 1:
            no_decay.append(param)
        else:
            decay.append(param)

    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def make_optimizer(model: torch.nn.Module, config: DictConfig):
    """
    Create optimizer based on config.

    config is the optimizer sub-config, expected to have at least:
      - type: "adam" | "sgd" | "soap"
      - fwd_lr
      - weight_decay
      - momentum, nesterov, betas, eps, update_freq (where relevant)
    """
    opt_type = config.type.lower()
    weight_decay = getattr(config, "weight_decay", 0.0)

    if opt_type == "adam":
        param_groups = separate_decay_params(model, weight_decay)
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=config.fwd_lr,
            betas=config.betas,
            eps=config.eps,
        )

    elif opt_type == "sgd":
        param_groups = separate_decay_params(model, weight_decay)
        optimizer = torch.optim.SGD(
            param_groups,
            lr=config.fwd_lr,
            momentum=config.momentum,
            nesterov=config.nesterov,
        )

    elif opt_type == "soap":
        from .soap import SOAP

        param_groups = separate_decay_params(model, weight_decay)
        optimizer = SOAP(
            param_groups,
            lr=config.fwd_lr,
            betas=config.betas,
            eps=config.eps,
            precondition_frequency=config.update_freq,
        )

    else:
        raise ValueError(f"Optimizer not recognized: {opt_type}")

    return optimizer