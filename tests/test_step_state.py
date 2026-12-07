# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Per-step layer tensors are freed after each update, without changing the update.

Under a sequential schedule every layer's forward tensors (node eligibilities, per-sample
probes, awareness weights) otherwise stay alive until the next step and sum over the
network, which on large networks exhausts GPU memory.
"""
import itertools

import pytest
import torch

from helpers import RULES, batches, build, step
from perturbatorch.learning.base import STEP_STATE


def _held(model):
    return [(type(layer).__name__, name) for layer, name in itertools.product(model._perturbed_layers, STEP_STATE)
            if isinstance(layer.__dict__.get(name), torch.Tensor)]


CASES = list(itertools.product(RULES, (False, True)))


@pytest.mark.parametrize("rule,batch_mode", CASES)
def test_no_layer_keeps_step_tensors_and_gradients_are_unchanged(rule, batch_mode):
    kwargs = {"layer_schedule.mode": "sequential", "noise.estimate_act_fn_grad": True, "batch_mode": batch_mode}
    grads = []
    for free in (True, False):
        model = build(rule, "conv", **kwargs)
        model.free_layer_state = free
        for x, y in batches("conv", n=2):
            for p in model.parameters():
                p.grad = None
            step(model, x, y)
        if free:
            assert not _held(model), _held(model)
        else:
            assert _held(model)  # the check above is not vacuous
        grads.append([p.grad.clone() for p in model.parameters()])
    for a, b in zip(*grads):
        assert torch.equal(a, b)
