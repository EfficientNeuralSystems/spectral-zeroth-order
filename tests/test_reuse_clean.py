# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""learning.layer_schedule.reuse_clean gives the estimates of the full passes with fewer rows.

With one active layer per pass, the noisy copies equal the clean rows upstream of the active layer's
stage, and the clean rows equal the cached clean pass downstream of it. The estimates must match the
full-pass schedule up to float rounding (float64 here); training amplifies rounding, so the first
step is compared tightly and the trajectory loosely.
"""
import pytest
import torch
from omegaconf import OmegaConf

from helpers import ROOT, RULES, net_config
from perturbatorch import utils
from perturbatorch.net import BPBaseNet, PerturbNet, construct_net

NETWORKS = {
    "mlp": ((1, 6, 6), dict(type="MLP", hidden_layer_sizes=[12, 8], bias=True)),
    "conv_pool": ((3, 8, 8), dict(type="conv", channel_sizes=[4, 6], kernel_sizes=[3, 3],
                                  strides=[1, 1], paddings=[1, 1], max_pooling=True, bottleneck_channels=3,
                                  hidden_layer_sizes=[], bias=True)),
    "conv_hidden": ((3, 8, 8), dict(type="conv", channel_sizes=[4, 6], kernel_sizes=[3, 3], strides=[1, 1],
                                    paddings=[1, 1], max_pooling=False, hidden_layer_sizes=[5], bias=True)),
}
LOSS = utils.make_loss_func("CCE", 0.1)


def _train(rule, network, reuse, steps=3, **learning):
    in_shape = NETWORKS[network][0]
    cfg = net_config(rule, NETWORKS[network][1], K=3, scale=1e-3, **{"layer_schedule.mode": "sequential",
                                                                     "layer_schedule.reuse_clean": reuse, **learning})
    torch.manual_seed(0)
    model = construct_net(in_shape, 4, cfg, "cpu")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.5)
    g = torch.Generator().manual_seed(1)
    losses, grads = [], []
    for index in range(steps):
        batch = 7 if index < steps - 1 else 3  # the last step is a partial batch
        x, y = torch.randn(batch, *in_shape, generator=g), torch.randint(0, 4, (batch,), generator=g)
        optimizer.zero_grad()
        losses.append(model.train_step(x, y, torch.nn.functional.one_hot(y, 4).to(x.dtype), LOSS))
        grads.append([None if p.grad is None else p.grad.clone() for p in model.parameters()])
        optimizer.step()
    return model, losses, grads


def _assert_reuse_matches(rule, network, steps=3, **learning):
    torch.set_default_dtype(torch.float64)
    case = (rule, network, learning)
    off, losses_off, grads_off = _train(rule, network, "false", steps, **learning)
    on, losses_on, grads_on = _train(rule, network, "true", steps, **learning)
    assert not off.reuse_clean and on.reuse_clean, case
    assert losses_on[0] == pytest.approx(losses_off[0], rel=1e-12), case
    # Aware runs route each probe through its own max-pool winner and read the slope at the clean rows,
    # which a cached and a recomputed clean pass round differently; a wrong reuse is off by >= 1e-4.
    rtol, atol = (1e-6, 1e-10) if learning.get("noise.estimate_act_fn_grad") else (1e-9, 1e-12)
    for a, b in zip(grads_off[0], grads_on[0]):
        assert (a is None) == (b is None), case
        if a is not None:
            torch.testing.assert_close(b, a, rtol=rtol, atol=atol, msg=lambda m: f"{case}: {m}")
    assert losses_on == pytest.approx(losses_off, rel=1e-7), case
    for a, b in zip(off.parameters(), on.parameters()):
        torch.testing.assert_close(b, a, rtol=1e-6, atol=1e-9, msg=lambda m: f"{case}: {m}")
    assert off.dist_sampler.step_count == on.dist_sampler.step_count, case  # same noise draws
    assert ([off.dist_sampler.param_ids.get(id(p)) for p in off.parameters()] ==
            [on.dist_sampler.param_ids.get(id(p)) for p in on.parameters()]), case


def test_reuse_clean_matches_the_full_passes_for_every_rule_and_network():
    for rule in RULES:
        for network in ("mlp", "conv_pool", "conv_hidden"):
            _assert_reuse_matches(rule, network)
    for rule in RULES:  # awareness: node- and weight-space readouts
        for network in ("mlp", "conv_pool"):
            _assert_reuse_matches(rule, network, **{"noise.estimate_act_fn_grad": True})


def test_reuse_clean_matches_with_rule_options():
    for rule, options in [
        ("NTWP", {"credit": "batch_scalar"}), ("SZOINF", {"batch_mode": False}),
        ("NTWP", {"noise.num_samples": 1}), ("WP", {"batch_mode": True}), ("SZO1", {"batch_mode": True}),
        ("NP", {"batch_mode": False}), ("SZO1", {"noise.kappa": 2.0}), ("SZO1", {"noise.kappa": 0.5}),
        ("SZOINF", {"input_selection": "leading_eigenvector"}), ("NTWP", {"grad_clip": 0.0}),
    ]:
        _assert_reuse_matches(rule, "mlp", **options)
    adaptive = {"grad_clip": "adaptive", "grad_clip_adaptive_warmup": 2, "grad_clip_adaptive_window": 4}
    for rule in ("NTWP", "SZOINF"):
        _assert_reuse_matches(rule, "conv_pool", **adaptive)


def test_reuse_clean_skips_the_upstream_and_clean_rows():
    """The point of the option: fewer rows through every stage but the active one."""
    for network in ("mlp", "conv_pool"):
        in_shape = NETWORKS[network][0]
        model = construct_net(in_shape, 4, net_config("WP", NETWORKS[network][1], K=3,
                                                      **{"layer_schedule.reuse_clean": "true"}), "cpu")
        assert len(set(model._layer_stage)) == len(model._layer_stage)  # one perturbed layer per stage here
        rows = []
        hooks = [m.register_forward_hook(lambda mod, i, o: rows.append(len(o))) for m in model._perturbed_layers]
        x, y = torch.randn(5, *in_shape), torch.randint(0, 4, (5,))
        model.train_step(x, y, torch.nn.functional.one_hot(y, 4).float(), LOSS)
        for h in hooks:
            h.remove()
        L, K, B = len(model._perturbed_layers), 3, 5
        reused = L * B + sum((K + 1) * B + (L - 1 - layer) * K * B for layer in range(L))
        assert sum(rows) == reused < L * L * (K + 1) * B, network


def test_reuse_clean_tells_the_active_layer_its_noisy_rows_are_clean(monkeypatch):
    """Under reuse_clean the active layer's noisy rows are copies of its clean rows, so the SZO conv layers skip
    comparing them (torch.equal is a host sync); outside the pass the flag is off again."""
    calls = []
    real = torch.equal
    monkeypatch.setattr(torch, "equal", lambda *a: calls.append(1) or real(*a))
    for rule, extra in (("SZO1", {"batch_mode": True}), ("SZOINF", {"batch_mode": True})):
        model = construct_net(NETWORKS["conv_pool"][0], 4, net_config(rule, NETWORKS["conv_pool"][1], K=2,
                              **{"layer_schedule.reuse_clean": "true", **extra}), "cpu")
        x, y = torch.randn(5, *NETWORKS["conv_pool"][0]), torch.randint(0, 4, (5,))
        model.train_step(x, y, torch.nn.functional.one_hot(y, 4).float(), LOSS)
        assert not calls, rule
        assert not any(getattr(layer, "noisy_rows_are_clean", False) for layer in model._perturbed_layers)


class _Net(BPBaseNet):
    def __init__(self, dropout=False):
        super().__init__()
        self.network = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(36, 8),
                                           torch.nn.Dropout(0.1) if dropout else torch.nn.ReLU(), torch.nn.Linear(8, 4))


def _perturb(reuse, dropout=False):
    noise = OmegaConf.load(ROOT / "conf/learning/WP.yaml").noise
    noise.num_samples = 2
    return PerturbNet(_Net(dropout), "wp", noise, layer_schedule=dict(mode="sequential", reuse_clean=reuse))


def test_auto_is_the_default_and_falls_back_where_true_refuses():
    cfg = net_config("NTWP", NETWORKS["conv_pool"][1])
    cfg.learning.layer_schedule.pop("reuse_clean")  # a missing key means auto
    assert construct_net((3, 8, 8), 4, cfg, "cpu").reuse_clean
    for rule in RULES:
        learning = OmegaConf.load(ROOT / f"conf/learning/{rule}.yaml")
        assert "layer_schedule" not in learning or str(learning.layer_schedule.reuse_clean) == "auto", rule

    def mlp(rule, reuse, **learning):
        cfg = net_config(rule, NETWORKS["mlp"][1], **{"layer_schedule.reuse_clean": reuse, **learning})
        return construct_net((1, 6, 6), 4, cfg, "cpu")

    simultaneous = {"layer_schedule.mode": "simultaneous"}
    assert not mlp("WP", "auto", **simultaneous).reuse_clean
    with pytest.raises(ValueError, match="reuse_clean"):
        mlp("WP", "true", **simultaneous)
    assert not _perturb("auto", dropout=True).reuse_clean
    with pytest.raises(ValueError, match="dropout"):
        _perturb("true", dropout=True)
    with pytest.raises(ValueError, match="auto, true or false"):
        mlp("WP", "sometimes")
