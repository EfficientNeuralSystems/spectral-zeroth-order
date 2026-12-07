# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Activation awareness (learning.noise.estimate_act_fn_grad): one convention for every rule.

After each forward the activation wrapper hands the active perturbed layer ``w = s**2``, ``s`` the slope
of the map from the layer's output to the activation: ``J^T 1`` at the clean output, and behind a max-pool
the clean pooled slope routed through each probe's own pool winner.
Node-space rules weight their node credit by ``w`` under the unweighted normaliser; weight-space rules
(WP, SZO1, SZOINF) reduce ``w`` to per-(example, channel) readout weights and weight each loss
differential before the batch mean. ``w = 1`` therefore reproduces the unaware update in every rule.
"""
import itertools

import pytest
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir

from helpers import NODE_RULES, ROOT, RULES, net_config, step
from perturbatorch.activation import ActivationLayer, awareness_weight, local_slope
from perturbatorch.conversion import NODE_ELIGIBILITY_RULES, SLOPE_READOUT_RULES
from perturbatorch.dist_samplers import NormalDistSampler
from perturbatorch.learning.np import NPConv2d, NPLinear
from perturbatorch.learning.output_side import readout_weights
from perturbatorch.learning.szo1 import SZO1Conv2d, SZO1Linear
from perturbatorch.learning.szoinf import SZOInfConv2d, SZOInfLinear
from perturbatorch.learning.wp import WPConv2d, WPLinear
from perturbatorch.maxpool import MaxPoolConvLayer
from perturbatorch.net import construct_net

SHAPES = {"conv": (3, 8, 8), "mlp": (5,)}
WEIGHT_RULES = ["WP", "SZO1", "SZOINF"]
K, B, C = 3, 5, 4


@pytest.fixture(autouse=True)
def fp64_default():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def _config(rule, aware, network="conv", **learning):
    net = (dict(type="mlp", hidden_layer_sizes=[6, 5], bias=True) if network == "mlp" else "conv")
    if rule == "BP":
        return net_config("BP", net, **{"noise": {"estimate_act_fn_grad": aware}})
    return net_config(rule, net, K=2, scale=1e-3, **{"noise.estimate_act_fn_grad": aware, **learning})


def _build(rule, aware, network="conv", **learning):
    torch.manual_seed(0)
    shape = SHAPES[network]
    return construct_net(shape[0] if network == "mlp" else shape, 3, _config(rule, aware, network, **learning), "cpu")


def _stacked(*shape, seed=0):
    """Clean rows then K copies of them (a sequential schedule: only the layer itself is perturbed)."""
    clean = torch.randn(B, *shape, generator=torch.Generator().manual_seed(seed))
    return torch.cat([clean, clean.repeat(K, *[1] * len(shape))])


def _sampler():
    return NormalDistSampler(scale=1e-2, num_samples=K, seed=3)


# --- which rules take it -------------------------------------------------------------------------------

def test_every_perturbation_rule_takes_awareness_and_the_guards_refuse_the_rest():
    assert set(NODE_RULES) == {r for r in RULES if r.lower() in NODE_ELIGIBILITY_RULES}
    assert set(WEIGHT_RULES) == {r for r in RULES if r.lower() in SLOPE_READOUT_RULES}
    for network, rule in itertools.product(SHAPES, RULES):
        model = _build(rule, True, network)
        model.free_layer_state = False  # the per-step state is read below
        loss = step(model, torch.randn(4, *SHAPES[network]), torch.tensor([0, 1, 2, 0]))
        assert torch.isfinite(torch.as_tensor(loss)), (network, rule)
        layers = [m for m in model._perturbed_layers if m.awareness is not None]
        assert layers and all(torch.all(m.awareness >= 0) for m in layers), (network, rule)  # w = s**2
        if rule in WEIGHT_RULES:  # the readout actually consumes it (not only the hand-off)
            assert all(m.act_readout and m.readout_weights is not None for m in layers), (network, rule)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    with pytest.raises(ValueError, match="estimate_act_fn_grad"):
        _build("BP", True)


def test_a_unit_slope_reproduces_the_unaware_network_update(monkeypatch):
    """w = 1 end to end: every rule, both nets, shared and per-example probes."""
    import perturbatorch.activation as activation
    cases = [(r, {}) for r in RULES] + [("SZOINF", {"batch_mode": False}), ("WP", {"batch_mode": True}),
                                      ("SZO1", {"batch_mode": True})]
    for network, (rule, options) in itertools.product(SHAPES, cases):
        grads = []
        for aware in (False, True):
            model = _build(rule, aware, network, **options)
            monkeypatch.setattr(activation, "awareness_weight", lambda s: torch.ones_like(s))
            step(model, torch.randn(4, *SHAPES[network], generator=torch.Generator().manual_seed(3)),
                 torch.tensor([0, 1, 2, 0]))
            monkeypatch.undo()
            grads.append([p.grad for p in model.parameters()])
        for a, b in zip(*grads):
            assert (a is None) == (b is None)
            if a is not None:
                torch.testing.assert_close(b, a, msg=f"{network} {rule} {options}")


# --- the slope and its weight ----------------------------------------------------------------------------

class NoisyNode(torch.nn.Module):
    """Stand-in for a perturbed layer: adds noise to the noisy copies of its output, records ``w``."""

    def __init__(self, seed=0, active=True, scale=1e-4):
        super().__init__()
        self.dist_sampler = type("Sampler", (), {"num_samples": K})()
        self.seed, self.active, self.scale, self.awareness = seed, active, scale, None

    def receive_awareness(self, weight):
        self.awareness = weight

    def forward(self, x):
        if not self.active:
            return x
        noise = self.scale * torch.randn(x[B:].shape, generator=torch.Generator().manual_seed(self.seed), dtype=x.dtype)
        return torch.cat([x[:B], x[B:] + noise])


def test_the_weight_is_the_squared_derivative_at_the_clean_output_for_any_activation():
    gelu_prime = lambda z: 0.5 * (1 + torch.erf(z / 2 ** 0.5)) + z * torch.exp(-z ** 2 / 2) / (2 * torch.pi) ** 0.5
    acts = {"relu": (torch.nn.ReLU(), lambda z: (z > 0).double()),
            "leaky": (torch.nn.LeakyReLU(0.01), lambda z: torch.where(z > 0, 1.0, 0.01)),
            "gelu": (torch.nn.GELU(), gelu_prime)}
    x = 2.5 * _stacked(C, 6, 6, seed=1)  # wide enough that GELU's slope is negative on some units
    assert (gelu_prime(x[:B]) < 0).any()
    for name, (act, prime) in acts.items():
        node = NoisyNode(seed=4, scale=0.5)  # large noise: the slope must be read at the clean output
        ActivationLayer(node, act, estimate_act_fn_grad=True).train()(x)
        w = node.awareness
        assert w.shape == (1, B, C, 6, 6), name
        assert torch.all(w >= 0), name  # sign-free, also where GELU's slope is negative
        torch.testing.assert_close(w[0], prime(x[:B]).pow(2))
    torch.testing.assert_close(awareness_weight(torch.tensor([-0.1, 0.5])), torch.tensor([0.01, 0.25]))
    y = torch.randn(B, C, generator=torch.Generator().manual_seed(9))
    torch.testing.assert_close(local_slope(torch.nn.LeakyReLU(0.1), y), torch.where(y > 0, 1.0, 0.1))


def _pooled(bias=None):
    torch.manual_seed(0)
    conv = NPConv2d(3, C, 3, padding=1, dist_sampler=_sampler())
    if bias is not None:
        with torch.no_grad():
            conv.weight.zero_()
            conv.bias.fill_(bias)
    pooled = MaxPoolConvLayer(conv, torch.nn.MaxPool2d(2, 2, return_indices=True))
    pooled.estimate_act_fn_grad = True  # as convert_model sets it
    return conv, ActivationLayer(pooled, torch.nn.LeakyReLU(0.01), estimate_act_fn_grad=True).train()


def test_the_pooled_weight_follows_each_probes_winner():
    """The clean pooled slope, routed through each noisy row's own pool indices."""
    conv, layer = _pooled()
    x = _stacked(3, 6, 6, seed=2)
    layer(x)
    w = conv.awareness
    assert w.shape == (K, B, C, 6, 6)
    clean = F.conv2d(x[:B], conv.weight, conv.bias, padding=1)
    p, idx = F.max_pool2d(clean, 2, return_indices=True)
    slope = torch.where(p > 0, 1.0, 0.01).pow(2)
    noisy = clean.unsqueeze(0) + conv.output_diff  # this layer's noisy rows
    _, noisy_idx = F.max_pool2d(noisy.flatten(0, 1), 2, return_indices=True)
    expected = F.max_unpool2d(slope.expand(K, *slope.shape).flatten(0, 1), noisy_idx, 2, output_size=(6, 6))
    torch.testing.assert_close(w, expected.reshape(w.shape))
    clean_route = F.max_unpool2d(slope, idx, 2, output_size=(6, 6))
    agree = (w == clean_route.unsqueeze(0)).double().mean()
    assert agree > 0.99  # the clean argmax differs only where a probe moves the winner


def test_a_tied_window_credits_the_unit_the_probe_made_win():
    """Every conv output 0.5: each 2x2 window is a four-way tie, broken by the probe, not by the clean index."""
    conv, layer = _pooled(bias=0.5)
    layer(_stacked(3, 6, 6, seed=2))
    winners = F.max_pool2d(conv.output_diff.flatten(0, 1), 2, return_indices=True)[1]  # argmax of the noise
    expected = F.max_unpool2d(torch.ones(winners.shape), winners, 2, output_size=(6, 6))
    torch.testing.assert_close(conv.awareness, expected.reshape(conv.awareness.shape))
    first = torch.zeros(6, 6)
    first[::2, ::2] = 1.0  # max-pool's own tie-break on the clean rows
    assert not torch.equal(conv.awareness, first.expand_as(conv.awareness))


# --- the readouts ----------------------------------------------------------------------------------------

LAYERS = {
    "np_linear": lambda: NPLinear(_sampler(), 5, C),
    "np_conv": lambda: NPConv2d(3, C, 3, padding=1, dist_sampler=_sampler()),
    "wp_linear": lambda: WPLinear(5, C, dist_sampler=_sampler()),
    "wp_conv": lambda: WPConv2d(3, C, 3, padding=1, dist_sampler=_sampler()),
    "szo1_linear": lambda: SZO1Linear(5, C, dist_sampler=_sampler()),
    "szo1_conv": lambda: SZO1Conv2d(3, C, 3, padding=1, dist_sampler=_sampler()),
    "szoinf_linear": lambda: SZOInfLinear(5, C, dist_sampler=_sampler(), batch_mode=True),
    "szoinf_conv": lambda: SZOInfConv2d(3, C, 3, padding=1, dist_sampler=_sampler(), batch_mode=True),
    "szoinf_linear_shared": lambda: SZOInfLinear(5, C, dist_sampler=_sampler(), batch_mode=False),
    "szoinf_conv_shared": lambda: SZOInfConv2d(3, C, 3, padding=1, dist_sampler=_sampler(), batch_mode=False),
}


def _unit_shape(name):
    return (C,) if "linear" in name else (C, 6, 6)


def _update_with(name, weight):
    """One forward + update of a fresh layer, aware with ``w`` if given; the same weights and noise each time."""
    torch.manual_seed(0)
    layer = LAYERS[name]().train()
    layer.act_readout = weight is not None and not name.startswith("np")
    layer(_stacked(5, seed=1) if "linear" in name else _stacked(3, 6, 6, seed=1))
    if weight is not None:
        layer.receive_awareness(weight)
    sf = torch.randn(K, B, generator=torch.Generator().manual_seed(4))
    layer.update_grads(sf)
    return layer, sf


def test_a_unit_weight_reproduces_the_unaware_update_in_every_rule():
    """Raw w (no renormalisation, unweighted normaliser): a slope of 1 everywhere changes nothing."""
    for name in LAYERS:
        off, _ = _update_with(name, None)
        on, _ = _update_with(name, torch.ones(1, B, *_unit_shape(name)))
        torch.testing.assert_close(on.weight.grad, off.weight.grad, msg=name)
        torch.testing.assert_close(on.bias.grad, off.bias.grad, msg=name)


def test_a_dead_unit_gets_no_update_and_the_weight_readout_formula_holds():
    for name in LAYERS:
        g = torch.Generator().manual_seed(2)
        w = torch.where(torch.rand(1, B, *_unit_shape(name), generator=g) > 0.4, 1.0, 0.01).pow(2)
        w[:, :, 0] = 0  # channel 0 dead for every example
        layer, sf = _update_with(name, w)
        assert torch.all(layer.weight.grad[0] == 0) and layer.bias.grad[0] == 0, name
        if name in ("wp_linear", "szo1_linear"):  # shared probe: row i uses mean_b dL_b w_bi
            sq, num = layer.get_normalization_values()
            coef = (sf * num / sq) @ w[0] / B
            torch.testing.assert_close(layer.weight.grad, (coef[:, :, None] * layer.weight_diff).mean(0), msg=name)
        if name == "wp_conv":  # positions weighted by the probe's own output change, Delta W x
            delta = torch.stack([F.conv2d(_stacked(3, 6, 6, seed=1)[:B], d, b, padding=1)
                                 for d, b in zip(layer.weight_diff, layer.bias_diff)])
            torch.testing.assert_close(layer.readout_weights, readout_weights(w, delta.flatten(3).pow(2)))
    conv_w = torch.rand(1, B, C, 6, 6, generator=torch.Generator().manual_seed(3))
    p = torch.rand(K, B, C, 36, generator=torch.Generator().manual_seed(4))
    torch.testing.assert_close(readout_weights(conv_w, p), (conv_w.flatten(3) * p).sum(-1) / p.sum(-1))


def test_node_credit_is_normalised_by_the_unweighted_energy():
    """The awareness weight enters the node credit only; the normaliser is the probe's full energy."""
    conv, layer = _pooled()
    layer(_stacked(3, 6, 6, seed=2))
    sq, _ = conv.get_normalization_values()
    torch.testing.assert_close(sq, conv.output_diff.pow(2).sum((-1, -2, -3)))


# --- networks ----------------------------------------------------------------------------------------------

def test_a_partial_batch_gives_the_gradients_of_a_fresh_model():
    """An inactive layer keeps the awareness of the last batch it was active in; it must not leak into a
    batch of another size."""
    torch.set_num_threads(2)
    cases = [(n, r, k) for n in ("conv", "mlp") for r in ("NP", "NTWP", "WP", "SZO1") for k in (1, 4)]
    cases += [("bottleneck", "NP", 1), ("bottleneck", "SZOINF", 4)]

    def build(network, rule, k):
        if network != "bottleneck":
            return _build(rule, True, network, **{"noise.num_samples": k}), SHAPES[network], 3
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / "conf")):
            cfg = compose(config_name="config", overrides=[
                "task=CIFARCNN", f"learning={rule}", f"learning.noise.num_samples={k}",
                "learning.noise.estimate_act_fn_grad=true", "device=cpu"])
        torch.manual_seed(0)
        return construct_net((3, 32, 32), 10, cfg, "cpu"), (3, 32, 32), 10

    for (network, rule, k), (first, second) in itertools.product(cases, [(6, 4), (4, 6)]):
        model, shape, classes = build(network, rule, k)
        g = torch.Generator().manual_seed(1)
        x1, y1 = torch.randn(first, *shape, generator=g), torch.randint(0, classes, (first,), generator=g)
        x2, y2 = torch.randn(second, *shape, generator=g), torch.randint(0, classes, (second,), generator=g)
        step(model, x1, y1, classes)
        step_count = model.dist_sampler.step_count
        for p in model.parameters():
            p.grad = None
        loss = step(model, x2, y2, classes)
        fresh, _, _ = build(network, rule, k)
        fresh.load_state_dict(model.state_dict())
        fresh.dist_sampler.step_count = step_count
        assert loss == step(fresh, x2, y2, classes), (network, rule, k, first)
        for (name, p), q in zip(model.named_parameters(), fresh.parameters()):
            assert p.grad is not None and torch.equal(p.grad, q.grad), (network, rule, k, first, name)
