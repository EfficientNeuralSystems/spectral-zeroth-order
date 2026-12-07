# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Network definitions: the task parameter budgets and the CNN options."""
import torch
from omegaconf import OmegaConf

from helpers import ROOT, RULES, net_config, step
from perturbatorch.net import construct_net


def _task(name, rule="BP"):
    cfg = OmegaConf.create(dict(seed=1))
    cfg.task = OmegaConf.load(ROOT / f"conf/task/{name}.yaml")
    cfg.learning = OmegaConf.load(ROOT / f"conf/learning/{rule}.yaml")
    return cfg


def test_task_configs_build_with_their_parameter_budgets():
    for task, in_shape, classes, params, rule in [
        ("CIFARCNN", (3, 32, 32), 10, 76_858, "BP"),
        ("CIFARCNN", (3, 32, 32), 10, 76_858, "NTWP"),
        ("FMNISTMLP", (1, 28, 28), 10, 397_510, "BP"),
        ("FMNISTMLP", (1, 28, 28), 10, 397_510, "SZOINF"),
    ]:
        model = construct_net(in_shape, classes, _task(task, rule), "cpu")
        assert sum(p.numel() for p in model.parameters()) == params, task
        if rule != "BP":
            assert model.reuse_clean, task
    bneck = construct_net((3, 32, 32), 10, _task("CIFARCNN"), "cpu")
    convs = [m for m in bneck.modules() if isinstance(m, torch.nn.Conv2d)]
    assert [(m.in_channels, m.out_channels) for m in convs] == [(3, 32), (32, 32), (32, 64), (64, 64), (64, 16)]
    assert convs[-1].kernel_size == (1, 1)
    assert [m.in_features for m in bneck.modules() if isinstance(m, torch.nn.Linear)] == [1024]


# --- the CNN -------------------------------------------------------------------------------------------


def _cnn(rule="BP", **network):
    net = dict(type="conv", channel_sizes=[4, 8], hidden_layer_sizes=[], kernel_sizes=3,
               strides=1, paddings=1, max_pooling=True, bias=True, **network)
    return net_config(rule, net, K=2, scale=1e-3)


def test_cnn_bottleneck_trains_with_every_rule():
    for rule in ["BP", *RULES]:
        for network in (dict(bottleneck_channels=2), dict()):
            torch.manual_seed(4)
            model = construct_net((3, 16, 16), 10, _cnn(rule, **network), "cpu")
            features = 2 * 4 * 4 if network else 8 * 4 * 4
            assert [m.in_features for m in model.modules() if isinstance(m, torch.nn.Linear)] == [features]
            x, y = torch.randn(2, 3, 16, 16), torch.tensor([2, 7])
            assert torch.isfinite(torch.as_tensor(step(model, x, y, classes=10))), (rule, network)
            convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
            assert all(m.weight.grad is not None and torch.isfinite(m.weight.grad).all() for m in convs), (rule, network)
            assert any(m.weight.grad.norm() > 0 for m in convs), (rule, network)
