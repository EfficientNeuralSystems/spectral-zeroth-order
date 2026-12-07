# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""learning.grad_clip (adaptive, or 0 = off) and its per-epoch clip counts.

adaptive: for every parameter tensor keep the last ``window`` pre-clip norms ||g||. After
``warmup`` norms, a step is clipped to ``factor x lower-median(previous window)`` when its norm
exceeds that; the current norm is recorded after the decision. The lower median is one of the
recorded norms, so scaling every estimate by a power of two scales the threshold exactly and clips
the same steps bit for bit. The history lives in layer buffers, so it is checkpointed.
"""
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import perturbatorch.utils as utils
from helpers import LOSS, ROOT, RULES, batches, build
from perturbatorch.learning.clipping import apply_grad_clip, enable_adaptive_clip

NORMS = [1.0, 2.0, 1.5, 1.2, 40.0, 1.1, 0.9, 25.0, 1.3, 5.5, 1.0]  # spikes at 4 and 7, moderate at 9


def _feed(norms, scale=1.0, **settings):
    """Apply the adaptive clip to weight gradients of the given norms; return (clipped flags, grads)."""
    torch.manual_seed(0)
    layer = torch.nn.Linear(3, 2)
    enable_adaptive_clip(layer, **{"factor": 5.0, "warmup": 3, "window": 4, **settings})
    direction = torch.tensor([[1.0, 2.0, 2.0], [0.0, 0.0, 0.0]]) / 3.0  # unit norm
    flags, grads = [], []
    for n in norms:
        layer.weight.grad = direction * n * scale
        flags.append(apply_grad_clip(layer.weight, "adaptive")[2])
        grads.append(layer.weight.grad.clone())
    return flags, grads, layer


def _expected(norms, factor, warmup, window):
    flags, history = [], []
    for n in norms:
        flags.append(len(history) >= max(warmup, 1) and
                     n > factor * np.sort(history[-window:])[(len(history[-window:]) - 1) // 2])
        history.append(n)
    return flags


def test_adaptive_clips_steps_above_factor_times_the_running_median():
    flags, grads, _ = _feed(NORMS)
    assert flags == _expected(NORMS, 5.0, 3, 4) and sum(flags) == 2 and flags[4] and flags[7]
    torch.testing.assert_close(grads[4].norm(), torch.tensor(5.0 * 1.2))  # clipped to factor x median
    flags, _, _ = _feed(NORMS, factor=3.0)
    assert flags == _expected(NORMS, 3.0, 3, 4) and flags[9]  # 5.5 > 3 x median(1.1, 0.9, 25, 1.3)
    flags, grads, _ = _feed([1.0, 1000.0, 1e6, 1.0, 1e9])
    assert flags == [False, False, False, False, True]  # no clipping during the warm-up
    _, _, layer = _feed([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert int(layer.grad_clip_count_weight) == 6
    assert sorted(layer.grad_clip_norms_weight.tolist()) == pytest.approx([3.0, 4.0, 5.0, 6.0])  # a ring


def test_adaptive_clip_is_scale_invariant():
    flags, grads, _ = _feed(NORMS)
    for scale in (128.0, 1 / 1024):
        scaled_flags, scaled_grads, _ = _feed(NORMS, scale=scale)
        assert flags == scaled_flags
        assert all(torch.equal(g * scale, h) for g, h in zip(grads, scaled_grads))
    # Real rules: loss x128 with lr / 128 under SGD gives the same trajectory and clips the same steps.
    for rule, network in [("WP", "mlp"), ("NP", "conv"), ("NTWP", "mlp"), ("SZOINF", "conv"), ("SZO1", "mlp")]:
        results = []
        for scale in (1.0, 128.0):
            model = build(rule, network, grad_clip="adaptive", grad_clip_adaptive_factor=1.5,
                          grad_clip_adaptive_warmup=2, grad_clip_adaptive_window=4)
            stats = utils.train(model, "cpu", batches(network, n=12), torch.optim.SGD(model.parameters(), lr=0.5 / scale),
                                1, lambda o, t, oh, s=scale: s * LOSS(o, t, oh), num_classes=3)
            results.append((stats, {k: v.clone() for k, v in model.state_dict().items()}))
        (a, state_a), (b, state_b) = results
        assert 0 < a["clip_clipped"] < a["clip_checked"], rule
        assert [a[k] for k in ("clip_checked", "clip_clipped", "clip_steps")] == \
               [b[k] for k in ("clip_checked", "clip_clipped", "clip_steps")], rule
        for key in state_a:
            assert torch.equal(state_a[key] * (128 if "grad_clip_norms" in key else 1), state_b[key]), (rule, key)


def test_adaptive_clip_buffers_defaults_and_validation():
    for rule in RULES:
        for clip in (0.0, "adaptive"):
            keys = [k for k in build(rule, grad_clip=clip).state_dict() if "grad_clip" in k]
            assert len(keys) == (2 * 2 * 2 if clip == "adaptive" else 0), (rule, clip)  # layers x params x buffers
        model = build(rule, grad_clip="adaptive")
        assert model._perturbed_layers[0].grad_clip_norms_weight.numel() == 100  # default window
        assert model._perturbed_layers[0].weight._adaptive_clip[2:] == (5.0, 50)  # default factor, warm-up
        yaml = OmegaConf.load(ROOT / f"conf/learning/{rule}.yaml")
        assert (yaml.grad_clip_adaptive_factor, yaml.grad_clip_adaptive_warmup,
                yaml.grad_clip_adaptive_window) == (5.0, 50, 100)
    for bad, match in [({"factor": 0.0}, "factor"), ({"factor": -1.0}, "factor"), ({"window": 0}, "window"),
                       ({"warmup": -1}, "warmup")]:
        with pytest.raises(ValueError, match=match):
            enable_adaptive_clip(torch.nn.Linear(2, 2), **{"factor": 5.0, "warmup": 3, "window": 4, **bad})
    layer = torch.nn.Linear(2, 2)
    layer.weight.grad = torch.ones(2, 2)
    with pytest.raises(ValueError, match="adaptive"):
        apply_grad_clip(layer.weight, "adaptive")  # no history buffers
    for clip in ("auto", 0.05):  # only the adaptive clip remains
        with pytest.raises(ValueError, match="'adaptive' or 0"):
            build("WP", grad_clip=clip)


def test_adaptive_clip_history_through_warmup():
    # Warm-up steps neither clip nor count as checked (a tiny factor clips everything afterwards).
    model = build("WP", grad_clip="adaptive", grad_clip_adaptive_factor=1e-6, grad_clip_adaptive_warmup=5,
                  grad_clip_adaptive_window=10)
    reference = build("WP", grad_clip=0.0)
    for m in (model, reference):
        torch.manual_seed(3)
        stats = utils.train(m, "cpu", batches(n=5), torch.optim.SGD(m.parameters(), lr=0.5), 1, LOSS, num_classes=3)
        assert stats["clip_checked"] == 0
    for key, value in reference.state_dict().items():
        assert torch.equal(value, model.state_dict()[key]), key
    stats = utils.train(model, "cpu", batches(n=2, seed=6), torch.optim.SGD(model.parameters(), lr=0.5), 2, LOSS,
                        num_classes=3)
    assert stats["clip_checked"] == stats["clip_clipped"] == 2 * 4


def test_adaptive_settings_are_inert_when_clipping_is_off():
    results = []
    for extra in ({}, {"grad_clip_adaptive_factor": 2.0, "grad_clip_adaptive_warmup": 1,
                       "grad_clip_adaptive_window": 3}):
        model = build("SZO1", grad_clip=0.0, **extra)
        utils.train(model, "cpu", batches(), torch.optim.SGD(model.parameters(), lr=0.5, momentum=0.9), 1, LOSS,
                    num_classes=3)
        results.append(model.state_dict())
    assert all(torch.equal(results[0][k], results[1][k]) for k in results[0])


# --- clip counts --------------------------------------------------------------------------------------


def test_clip_counts_per_tensor_and_step():
    # Warm-up 1: the first step's threshold is +inf (not counted); 2 layers x (weight, bias) x 2 later steps.
    for clip, factor, rate in [(0.0, 5.0, None), ("adaptive", 1e-9, 1.0), ("adaptive", 1e9, 0.0)]:
        model = build("WP", grad_clip=clip, grad_clip_adaptive_factor=factor, grad_clip_adaptive_warmup=1)
        stats = utils.train(model, "cpu", batches(n=3), torch.optim.SGD(model.parameters(), lr=0.1), 1, LOSS,
                            num_classes=3)
        expected = (0, 0, 0) if rate is None else (8, rate * 8, rate * 2)
        assert (stats["clip_checked"], stats["clip_clipped"], stats["clip_steps"]) == expected, (clip, factor)
    model = build("WP", grad_clip="adaptive", grad_clip_adaptive_factor=1e-9, grad_clip_adaptive_warmup=1)
    model._perturbed_layers[1].grad_clip = 0.0  # only the first layer clips
    stats = utils.train(model, "cpu", batches(n=3), torch.optim.SGD(model.parameters(), lr=0.1), 1, LOSS,
                        num_classes=3)
    assert (stats["clip_checked"], stats["clip_clipped"], stats["clip_steps"]) == (4, 4, 2)
    assert not any(hasattr(p, "_capture_clip_stats") for p in model.parameters())


def test_clipping_never_reads_a_value_back_to_the_host(monkeypatch):
    """apply_grad_clip keeps norm, threshold and decision on the device: no .item() / bool() / float() sync."""
    def refuse(*args, **kwargs):
        raise AssertionError("host sync in apply_grad_clip")
    for clip in ("adaptive", 0.0):
        torch.manual_seed(0)
        layer = torch.nn.Linear(3, 2)
        if clip == "adaptive":
            enable_adaptive_clip(layer, factor=2.0, warmup=2, window=3)
        layer.weight._capture_clip_stats = True
        with monkeypatch.context() as m:
            for name in ("item", "tolist", "__bool__", "__float__", "__int__", "__index__"):
                m.setattr(torch.Tensor, name, refuse)
            for n in (1.0, 2.0, 50.0, 1.5):
                layer.weight.grad = torch.full((2, 3), n)
                apply_grad_clip(layer.weight, clip)
