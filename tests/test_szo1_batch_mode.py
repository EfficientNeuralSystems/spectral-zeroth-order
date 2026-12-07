# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""SZO1 batch_mode: each element's probe shaped by its own Gramian C_b.

Conv: C_b is the sample's patch Gramian (rank up to min(L, d)), kappa live.
Linear: C_b is rank one, so the layer is built as SZOINF batch_mode.
"""

import pytest
import torch
import torch.nn.functional as F

from perturbatorch.conversion import convert_model
from perturbatorch.dist_samplers import NormalDistSampler
from perturbatorch.learning import szo1
from perturbatorch.learning.szo1 import (
    SZO1Conv2d, factored_per_sample_probe, per_sample_spectral_shape,
    spectral_shape,
)
from perturbatorch.learning.ntwp import NTWPConv2d
from perturbatorch.learning.szoinf import SZOInfLinear


@pytest.fixture
def float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


# L < d takes the dual (L x L) route, L > d the primal (d x d) one.
@pytest.mark.parametrize("L,d", [(4, 9), (12, 5)])
@pytest.mark.parametrize("kappa", [0.5, 1.0, 2.0, 3.0])
def test_matches_explicit_per_sample_spectral_shape(float64, L, d, kappa):
    torch.manual_seed(0)
    S, B, O = 2, 3, 4
    patches = torch.randn(B, L, d)
    phi = torch.randn(S, B, O, d)
    got = per_sample_spectral_shape(phi, patches, kappa)
    for b in range(B):
        ref = phi[:, b] @ spectral_shape(patches[b].T @ patches[b], kappa)
        torch.testing.assert_close(got[:, b], ref, rtol=1e-7, atol=1e-9)


def _layer(batch_mode, kappa, B=3, cin=2, cout=4, S=2, H=5):
    torch.manual_seed(1)
    ds = NormalDistSampler(scale=1e-3, num_samples=S)
    layer = SZO1Conv2d(cin, cout, 3, padding=1, bias=True, dist_sampler=ds,
                       kappa=kappa, batch_mode=batch_mode)
    layer.grad_clip = 0.0
    layer.active = True
    layer.train()
    ds.step()
    torch.manual_seed(0)
    x = torch.randn(B, cin, H, H)
    out = layer(x.repeat(S + 1, 1, 1, 1))
    return layer, x, out


@pytest.mark.parametrize("kappa", [1.0, 2.0])
def test_conv_forward_matches_explicit_convolution(float64, kappa):
    layer, x, out = _layer(True, kappa)
    S, B = layer.weight_diff.shape[:2]
    noisy = out[B:].reshape(S, B, *out.shape[1:])
    for s in range(S):
        for b in range(B):
            ref = F.conv2d(x[b:b + 1], layer.weight + layer.weight_diff[s, b],
                           bias=layer.bias + layer.bias_diff[s, b], padding=1)[0]
            torch.testing.assert_close(noisy[s, b], ref, rtol=1e-12, atol=1e-12)


# H=2: L = 4 patches in d = 3*9 + 1 = 28 dims (factored); H=5: L = 25 (dense).
@pytest.mark.parametrize("H", [2, 5])
def test_probe_lives_in_each_samples_own_patch_span(float64, H):
    """The point of batch_mode: Delta W_b's input side spans sample b's patches only."""
    layer, x, _ = _layer(True, 1.0, cin=3, H=H)
    weight_diff, bias_diff = layer.dense_probes()
    S, B, O = weight_diff.shape[:3]
    dW = torch.cat([weight_diff.reshape(S, B, O, -1), bias_diff[..., None]], -1)
    for b in range(B):
        P = F.unfold(x[b:b + 1], 3, padding=1)[0].T
        P = torch.cat([P, torch.ones(len(P), 1)], 1)  # (L, d)
        Q, _ = torch.linalg.qr(P.T)
        residual = dW[:, b] - dW[:, b] @ Q @ Q.T
        assert residual.abs().max() < 1e-10 * dW[:, b].abs().max()


def test_conversion_aliases_linear_to_szoinf_and_keeps_ntwp_off(float64):
    def convert(method, batch_mode):
        model = torch.nn.Sequential(torch.nn.Conv2d(2, 3, 3), torch.nn.Flatten(), torch.nn.Linear(3, 2))
        ds = NormalDistSampler(scale=1e-3, num_samples=1)
        noise = {"estimate_act_fn_grad": False, "kappa": 1.0}
        return convert_model(model, method, noise, ds, batch_mode=batch_mode)

    model = convert("szo1", True)
    assert isinstance(model[0], SZO1Conv2d) and model[0].batch_mode
    assert isinstance(model[2], SZOInfLinear) and model[2].batch_mode

    # NTWP has no per-element mode: batch_mode is ignored, whatever its
    # value, and its layers keep shared noise (NP's default, True, must not leak in).
    for batch_mode in (None, False, True):
        layer = convert("ntwp", batch_mode)[0]
        assert isinstance(layer, NTWPConv2d) and not layer.batch_mode
    # WP: one weight perturbation shared by the batch, or one per element.
    for batch_mode in (False, True):
        model = convert("wp", batch_mode)
        assert model[0].batch_mode == batch_mode and model[2].batch_mode == batch_mode


@pytest.mark.parametrize("batch_mode", [False, True])
def test_ntwp_layers_ignore_batch_mode(float64, batch_mode):
    """Constructed directly, the flag is accepted and the draw stays shared."""
    ds = NormalDistSampler(scale=1e-3, num_samples=2)
    layer = NTWPConv2d(2, 3, 3, padding=1, dist_sampler=ds, batch_mode=batch_mode)
    layer.grad_clip, layer.active = 0.0, True
    layer.train()
    ds.step()
    layer(torch.randn(3 * 4, 2, 5, 5))
    assert not layer.batch_mode and layer.weight_diff.shape == (2, *layer.weight.shape)


# Factored probes (L <= d / 2): Delta W_sb = probe_coef[s, b] @ probe_patches[b].
# 2x2 input, 3x3 kernel, padding 1: L = 4 patches in d = 3*9 + 1 = 28 dims.
FACTORED = dict(cin=3, H=2)


class _IdentityNoise:
    """Stands in for the sampler: (S=1, B, L, L) identity noise exposes the right factor."""
    num_samples = 1

    def sample(self, like, device, key=None, batch_size=None):
        return torch.eye(like.shape[-1]).expand(1, batch_size, *like.shape).clone()  # fresh, like the sampler's


@pytest.mark.parametrize("kappa", [0.5, 1.0, 2.0, 3.0, 4.0, 1.5])
def test_factored_probe_has_the_dense_probe_covariance(float64, kappa):
    """Rows of Delta W are g R P (factored) vs phi C^{kappa/2} / t (dense), g, phi ~ N(0, I):
    equal in distribution iff (R P)^T (R P) = C^kappa / Tr(C^kappa)."""
    torch.manual_seed(0)
    B, L, d = 3, 4, 9
    patches = torch.randn(B, L, d)
    # Odd kappa starts from (O, L) noise, even integer kappa from dense (O, d) noise: identity needs O = L / d
    O = d if (float(kappa) == int(kappa) and int(kappa) % 2 == 0) else L
    root, gram = factored_per_sample_probe(_IdentityNoise(), torch.empty(O, d), patches, kappa)
    torch.testing.assert_close(gram, patches @ patches.mT)
    for b in range(B):
        factor = root[0, b] @ patches[b]
        dense = spectral_shape(patches[b].T @ patches[b], kappa)
        torch.testing.assert_close(factor.T @ factor, dense @ dense.T, rtol=1e-8, atol=1e-10)


def test_factored_probe_is_used_only_where_it_applies(float64):
    layer, _, _ = _layer(True, 2.0, **FACTORED)
    assert layer.probe_coef is not None and layer.weight_diff is None
    layer, _, _ = _layer(True, 2.0)  # 5x5 input: L = 25 > d / 2
    assert layer.probe_coef is None and layer.weight_diff is not None


@pytest.mark.parametrize("kappa", [1.0, 2.0])
@pytest.mark.parametrize("noisy_rows", ["clean copies", "upstream noise"])
def test_factored_forward_matches_explicit_convolution(float64, kappa, noisy_rows):
    layer, x, _ = _layer(True, kappa, **FACTORED)
    S, B = layer.probe_coef.shape[:2]
    rows = x.repeat(S + 1, 1, 1, 1)
    if noisy_rows == "upstream noise":
        rows[B:] += 1e-2 * torch.randn_like(rows[B:])
    layer.dist_sampler.step()
    out = layer(rows)
    weight_diff, bias_diff = layer.dense_probes()
    torch.testing.assert_close(out[:B], F.conv2d(x, layer.weight, bias=layer.bias, padding=1))
    noisy = out[B:].reshape(S, B, *out.shape[1:])
    for s in range(S):
        for b in range(B):
            r = rows[B * (s + 1) + b: B * (s + 1) + b + 1]
            ref = F.conv2d(r, layer.weight + weight_diff[s, b], bias=layer.bias + bias_diff[s, b], padding=1)[0]
            torch.testing.assert_close(noisy[s, b], ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("readout", [False, True])
def test_factored_update_matches_dense_update_of_the_same_probes(float64, readout):
    layer, _, _ = _layer(True, 2.0, **FACTORED)
    S, B, O = layer.probe_coef.shape[:3]
    weight_diff, bias_diff = layer.dense_probes()
    torch.manual_seed(3)
    if readout:
        layer.readout_weights = torch.rand(S, B, O)
    scaling = torch.randn(S, B)
    factored = layer.get_normalization_values()[0]
    layer.update_grads(scaling.clone())
    grads = layer.weight.grad.clone(), layer.bias.grad.clone()

    layer.probe_coef = None
    layer.weight_diff, layer.bias_diff = weight_diff, bias_diff
    torch.testing.assert_close(factored, layer.get_normalization_values()[0])
    layer.update_grads(scaling.clone())
    torch.testing.assert_close(grads, (layer.weight.grad, layer.bias.grad))


def test_kappa_one_batch_mode_runs_no_eigendecomposition(float64, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("eigh called")
    monkeypatch.setattr(torch.linalg, "eigh", refuse)
    for H in (2, 5):  # factored and dense routes
        layer, _, _ = _layer(True, 1.0, cin=3, H=H)
    assert layer.probe_coef is None and layer.weight_diff is not None  # H=5 took the dense route


# Conv route of the kappa = 1 probes (L > d / 2): the kernels G_sb P_b / ||P_b||_F come from a grouped
# conv2d_weight and the norm from a box filter, without unfolding the patches (_root_forward).


def test_root_probe_has_the_dense_probe_covariance(float64, monkeypatch):
    """With one-hot noise (output channel o carries position o), the rows of Delta W are the
    patches / ||P_b||_F, so Delta W^T Delta W = C_b / Tr C_b, the dense kappa = 1 covariance."""
    monkeypatch.setattr("perturbatorch.learning.szo1.per_sample_spectral_shape",
                        lambda *a: pytest.fail("kappa = 1 root probes must not decompose"))
    ds = NormalDistSampler(scale=1.0, num_samples=1)
    ds.sample = lambda like, device, key=None, batch_size=None: \
        torch.eye(like.shape[0]).reshape(1, 1, *like.shape).expand(1, batch_size, *like.shape).clone()
    layer = SZO1Conv2d(1, 9, 3, padding=1, bias=True, dist_sampler=ds, kappa=1.0, batch_mode=True)
    layer.grad_clip, layer.active = 0.0, True
    layer.train()
    torch.manual_seed(0)
    x = torch.randn(3, 1, 3, 3)
    layer(x.repeat(2, 1, 1, 1))
    assert layer.probe_coef is None
    dW = torch.cat([layer.weight_diff.flatten(3), layer.bias_diff[..., None]], -1)[0]  # (B, O, d)
    for b in range(len(x)):
        P = torch.cat([F.unfold(x[b:b + 1], 3, padding=1)[0].T, torch.ones(9, 1)], 1)
        torch.testing.assert_close(dW[b].T @ dW[b], spectral_shape(P.T @ P, 1.0) @ spectral_shape(P.T @ P, 1.0))


def test_root_probe_is_used_only_where_it_applies(float64, monkeypatch):
    calls = []
    real = szo1.per_sample_spectral_shape
    monkeypatch.setattr(szo1, "per_sample_spectral_shape", lambda *a: calls.append("per_sample_spectral_shape") or real(*a))
    layer, _, _ = _layer(True, 1.0)  # Gaussian noise, kappa 1, L > d / 2: the conv route
    assert not calls and layer.probe_coef is None and layer.weight_diff is not None
    for kappa in (2.0, 3.0):  # integer kappa: the conv route too
        _layer(True, kappa)
    assert not calls
    _layer(True, 1.5)  # non-integer kappa: the dense spectral shape (eigh)
    assert calls == ["per_sample_spectral_shape"]


@pytest.mark.parametrize("noisy_rows", ["clean copies", "upstream noise"])
@pytest.mark.parametrize("readout", [False, True])
def test_root_forward_matches_explicit_convolution(float64, noisy_rows, readout):
    layer, x, _ = _layer(True, 1.0)
    layer.act_readout = readout
    S, B = layer.weight_diff.shape[:2]
    rows = x.repeat(S + 1, 1, 1, 1)
    if noisy_rows == "upstream noise":
        rows[B:] += 1e-2 * torch.randn_like(rows[B:])
    layer.dist_sampler.step()
    out = layer(rows)
    clean = F.conv2d(x, layer.weight, bias=layer.bias, padding=1)
    torch.testing.assert_close(out[:B], clean)
    noisy = out[B:].reshape(S, B, *out.shape[1:])
    for s in range(S):
        for b in range(B):
            r = rows[B * (s + 1) + b: B * (s + 1) + b + 1]
            ref = F.conv2d(r, layer.weight + layer.weight_diff[s, b], bias=layer.bias + layer.bias_diff[s, b],
                           padding=1)[0]
            torch.testing.assert_close(noisy[s, b], ref, rtol=1e-12, atol=1e-12)
    if readout:
        torch.testing.assert_close(layer._readout_positions, (noisy - clean).flatten(3).pow(2))


@pytest.mark.parametrize("kappa", [2.0, 3.0, 4.0])
def test_integer_kappa_root_probe_has_the_dense_probe_covariance(float64, monkeypatch, kappa):
    """Integer kappa on the conv route, without an eigh: odd kappa starts from one-hot output-position noise
    (O = L), even kappa from one-hot dense kernel noise (O = d + 1); then Delta W^T Delta W = C^kappa / Tr C^kappa."""
    monkeypatch.setattr("perturbatorch.learning.szo1.per_sample_spectral_shape",
                        lambda *a: pytest.fail("integer kappa root probes must not decompose"))
    ds = NormalDistSampler(scale=1.0, num_samples=1)
    ds.sample = lambda like, device, key=None, batch_size=None: \
        torch.eye(like.shape[0]).reshape(1, 1, *like.shape).expand(1, batch_size, *like.shape).clone()
    # 3x3 input, one channel, 3x3 kernel, padding 1: L = 9 positions, d + 1 = 10 (bias); L > d / 2: conv route
    O = 10 if int(kappa) % 2 == 0 else 9
    layer = SZO1Conv2d(1, O, 3, padding=1, bias=True, dist_sampler=ds, kappa=kappa, batch_mode=True)
    layer.grad_clip, layer.active = 0.0, True
    layer.train()
    torch.manual_seed(0)
    x = torch.randn(3, 1, 3, 3)
    layer(x.repeat(2, 1, 1, 1))
    assert layer.probe_coef is None
    dW = torch.cat([layer.weight_diff.flatten(3), layer.bias_diff[..., None]], -1)[0]  # (B, O, d + 1)
    for b in range(len(x)):
        P = torch.cat([F.unfold(x[b:b + 1], 3, padding=1)[0].T, torch.ones(9, 1)], 1)
        shape = spectral_shape(P.T @ P, kappa)
        torch.testing.assert_close(dW[b].T @ dW[b], shape @ shape)


def test_all_zero_example_gets_a_zero_probe():
    """A bias-free layer whose input is zero for one example (Tr C_b = 0) must not poison the step with
    noise / 0: that example's probe is zero, every route stays finite (float32, as in training)."""
    ds = NormalDistSampler(scale=1e-2, num_samples=2)
    for kappa in (1.0, 2.0, 3.0, 4.0):
        for H in (2, 6):  # L <= d / 2: factored route; L > d / 2: conv route
            torch.manual_seed(0)
            layer = SZO1Conv2d(3, 4, 3, padding=1, bias=False, dist_sampler=ds, kappa=kappa, batch_mode=True)
            layer.grad_clip, layer.active = 0.0, True
            layer.train()
            ds.step()
            x = torch.randn(3, 3, H, H)
            x[1] = 0
            assert torch.isfinite(layer(x.repeat(3, 1, 1, 1))).all()
            weight_diff, _ = layer.dense_probes()
            assert not weight_diff[:, 1].any()
            layer.update_grads(torch.randn(2, 3))
            assert torch.isfinite(layer.weight.grad).all()
