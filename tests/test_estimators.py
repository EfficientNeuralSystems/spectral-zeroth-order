# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Estimator-level properties of the learning rules: credit, batch_mode, SZO-kappa spectral shaping,
SZO-inf patch selection and dtype handling."""
import itertools
import math

import pytest
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from helpers import ROOT, RULES, batches, build, net_config, step
from perturbatorch.dist_samplers import NormalDistSampler
from perturbatorch.learning.szo1 import (SZO1Conv2d, SZO1Linear, matpow_h, shared_root_free_conv_probe,
                                         shared_root_free_probe, spectral_shape, sqrtmh_robust)
from perturbatorch.learning.szoinf import (SZOInfLinear, _energy_weighted_patch_conv, _patch_products_conv,
                                           select_representative_input, select_representative_patch)
from perturbatorch.learning.wp import WPConv2d, WPLinear
from perturbatorch.net import construct_net


def test_every_rule_trains_the_paper_cnn():
    torch.set_num_threads(2)
    for rule in ["BP", *RULES]:
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / "conf")):
            cfg = compose(config_name="config", overrides=[
                "task=CIFARCNN", f"learning={rule}", "learning.noise.num_samples=2", "device=cpu"])
        torch.manual_seed(42)
        model = construct_net((3, 32, 32), 10, cfg, "cpu")
        x, y = torch.randn(2, 3, 32, 32), torch.tensor([1, 7])
        loss = model.train_step(x, y, F.one_hot(y, 10).float(), lambda o, t, _: F.cross_entropy(o, t, reduction="none"))
        assert math.isfinite(float(loss)), rule
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()), rule


# --- learning.credit and learning.batch_mode ----------------------------------------------------------


def _mlp_grads(rule, kappa=None, seed=0, drop=(), **learning):
    """One train_step of a 12-8-4 MLP; the noise does not depend on ``learning``. ``drop`` removes
    learning keys, so the code default for a missing key is used."""
    cfg = net_config(rule, dict(type="MLP", hidden_layer_sizes=[8], bias=True), K=1, scale=1e-4, **learning)
    for key in drop:
        cfg.learning.pop(key, None)
    if kappa is not None:
        cfg.learning.noise.kappa = kappa
    torch.manual_seed(seed)
    model = construct_net(12, 4, cfg, "cpu")
    torch.manual_seed(seed + 1000)
    x, y = torch.randn(16, 12), torch.randint(0, 4, (16,))
    model.train_step(x, y, F.one_hot(y, 4).float(), lambda o, t, oh: ((o - oh) ** 2).mean(dim=-1))
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_batch_scalar_credit_is_a_no_op_for_wp_and_live_for_np():
    """WP and SZO-kappa already average the loss differential over the batch, so collapsing it to its
    batch mean first changes nothing (up to float32 reassociation). NP and NTWP have per-sample credit."""
    for rule, kappa in [("WP", None), ("SZO1", 1.0), ("SZO1", 2.0)]:
        native, collapsed = _mlp_grads(rule, kappa), _mlp_grads(rule, kappa, credit="batch_scalar")
        assert native.keys() == collapsed.keys() and native
        for name in native:
            torch.testing.assert_close(native[name], collapsed[name], rtol=1e-5, atol=1e-7)
    for rule in ["NP", "NTWP"]:
        native, collapsed = _mlp_grads(rule, drop=("batch_mode",)), \
            _mlp_grads(rule, drop=("batch_mode",), credit="batch_scalar")
        assert any(not torch.equal(native[n], collapsed[n]) for n in native), rule
    with pytest.raises(ValueError, match="unknown credit mode"):
        _mlp_grads("WP", credit="per_sample")
    cfg = net_config("NP")
    del cfg.learning.credit
    assert construct_net(6, 3, cfg, "cpu").credit == "native"


def test_batch_mode_is_off_in_code_by_default_and_changes_the_estimate():
    for rule, kappa in [("WP", None), ("SZO1", 1.0)]:
        default = _mlp_grads(rule, kappa, drop=("batch_mode",))  # no key: the code default
        off, on = _mlp_grads(rule, kappa, batch_mode=False), _mlp_grads(rule, kappa, batch_mode=True)
        assert all(torch.equal(default[n], off[n]) for n in default), rule
        assert any(not torch.equal(default[n], on[n]) for n in default), rule


def test_batch_mode_reduces_variance_and_keeps_the_scale():
    """Per-example perturbations draw B probes per step instead of one: less variance. WP keeps its
    mean; on a linear layer SZO-1's per-example probe (shaped by the example's own C_b) is unbiased for the
    gradient.

    A wrong per-probe normaliser keeps the direction but rescales the update, which shows up only as a
    shifted learning-rate optimum; the scale check guards against that.
    """
    for rule, kappa in [("WP", None), ("SZO1", 1.0)]:
        spreads = []
        for batch_mode in (False, True):
            cfg = net_config(rule, dict(type="MLP", hidden_layer_sizes=[8], bias=True), K=1, scale=1e-4,
                             batch_mode=batch_mode)
            if kappa is not None:
                cfg.learning.noise.kappa = kappa
            torch.manual_seed(0)
            model = construct_net(12, 4, cfg, "cpu")
            torch.manual_seed(1000)
            x, y = torch.randn(16, 12), torch.randint(0, 4, (16,))
            grads = []
            for _ in range(200):  # the sampler advances each step; the weights do not change
                model.train_step(x, y, F.one_hot(y, 4).float(), lambda o, t, oh: ((o - oh) ** 2).mean(dim=-1))
                grads.append(model.network[1].layer.weight.grad.clone())
            gs = torch.stack(grads)
            spreads.append(float((gs - gs.mean(0)).pow(2).sum(dim=(1, 2)).mean() / gs.mean(0).pow(2).sum()))
        assert spreads[1] < spreads[0], (rule, spreads)

    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    A, Y, W0 = torch.randn(24, 10) * torch.logspace(0, -1, 10), torch.randn(24, 4), torch.randn(4, 10) * 0.1

    def mean_estimate(cls, **kw):
        torch.manual_seed(1)
        ds = NormalDistSampler(scale=1e-4, num_samples=1)
        layer = cls(10, 4, bias=False, dist_sampler=ds, **kw)
        layer.weight.data = W0.clone()
        layer.grad_clip, layer.active = 0.0, True
        acc = []
        for _ in range(1500):
            ds.step()
            per = ((layer(A.repeat(2, 1)) - Y.repeat(2, 1)) ** 2).mean(-1)
            layer.weight.grad = None
            layer.update_grads((per[24:] - per[:24]).unsqueeze(0))
            acc.append(layer.weight.grad.clone())
        return torch.stack(acc).mean(0)

    shared, per_element = mean_estimate(WPLinear, batch_mode=False), mean_estimate(WPLinear, batch_mode=True)
    assert 0.8 < float(per_element.norm() / shared.norm()) < 1.25
    # SZO-1 batch_mode linear is SZOINF batch_mode: E[(phi x̂_b) x̂_b^T credit] = g_b x̂_b x̂_b^T = g_b,
    # so its mean is the per-example-averaged gradient itself (the loss is a per-example mean over 4 outputs).
    exact = 2 * ((A @ W0.T - Y).T @ A) / (4 * 24)
    estimate = mean_estimate(SZOInfLinear, batch_mode=True)
    assert F.cosine_similarity(estimate.flatten(), exact.flatten(), dim=0) > 0.98
    assert 0.9 < float(estimate.norm() / exact.norm()) < 1.1


def test_batch_mode_conv_equals_an_explicit_per_example_convolution():
    """batch_mode folds the probe and batch axes into conv groups; example b must get kernel b."""
    torch.set_default_dtype(torch.float64)
    B, cin, cout, H, S = 5, 3, 4, 7, 2
    for (cls, kw), batch_mode in itertools.product([(WPConv2d, {}), (SZO1Conv2d, {"kappa": 1.0}),
                                                    (SZO1Conv2d, {"kappa": 2.0})], (False, True)):
        torch.manual_seed(0)
        x = torch.randn(B, cin, H, H)
        torch.manual_seed(1)
        ds = NormalDistSampler(scale=1e-3, num_samples=S)
        layer = cls(cin, cout, 3, padding=1, bias=True, dist_sampler=ds, batch_mode=batch_mode, **kw)
        layer.grad_clip, layer.active = 0.0, True
        layer.train()
        ds.step()
        noisy = layer(x.repeat(S + 1, 1, 1, 1))[B:].reshape(S, B, cout, H, H)
        for s, b in itertools.product(range(S), range(B)):
            dW = layer.weight_diff[s, b] if batch_mode else layer.weight_diff[s]
            db = layer.bias_diff[s, b] if batch_mode else layer.bias_diff[s]
            ref = F.conv2d(x[b:b + 1], layer.weight + dW, bias=layer.bias + db, padding=1)[0]
            torch.testing.assert_close(noisy[s, b], ref, rtol=1e-12, atol=1e-12)


def test_batch_mode_probes_live_in_each_examples_own_inputs():
    """SZO1 batch_mode: example b's probe is Z_b C_b^{kappa/2} / sqrt Tr C_b^kappa. Its rows lie in the span of
    b's own (augmented) inputs or patches, the mean probe energy is out * scale^2 as for the batch Gramian, a
    linear probe is the rank-one (Z_b x̂_b) x̂_b^T (SZOINF's), and a conv probe is what example b's noisy rows see."""
    torch.set_default_dtype(torch.float64)
    B, S, scale = 3, 2, 1e-3
    torch.manual_seed(0)
    ds = NormalDistSampler(scale=scale, num_samples=S)
    lin = SZOInfLinear(6, 4, bias=True, dist_sampler=ds, batch_mode=True)
    conv = SZO1Conv2d(2, 3, 3, padding=1, bias=True, dist_sampler=ds, kappa=1.0, batch_mode=True)
    x, xc = torch.randn(B, 6), torch.randn(B, 2, 4, 4)
    energy = {"linear": [], "conv": []}
    for _ in range(400):
        for kind, layer, inp in (("linear", lin, x), ("conv", conv, xc)):
            layer.grad_clip, layer.active = 0.0, True
            ds.step()
            noisy = layer(inp.repeat(S + 1, *[1] * (inp.dim() - 1)))[B:]
            if kind == "linear":  # SZOINF keeps the rank-one probe factored: noise (S, B, out), a* (B, d+1)
                dW = layer._noise[..., None] * layer._a_star_aug[None, :, None, :]
            else:
                dW = torch.cat([layer.weight_diff.flatten(3), layer.bias_diff.unsqueeze(-1)], -1)  # (S, B, out, d+1)
            rows = (torch.cat([inp, torch.ones(B, 1)], 1)[:, None] if kind == "linear" else
                    torch.cat([F.unfold(inp, 3, padding=1), torch.ones(B, 1, 16)], 1).transpose(1, 2))
            for b in range(B):
                Q = torch.linalg.qr(rows[b].T)[0]  # orthonormal basis of example b's inputs
                torch.testing.assert_close(dW[:, b] @ Q @ Q.T, dW[:, b], rtol=0, atol=1e-12)
            energy[kind].append(float(dW.pow(2).sum((2, 3)).mean()))
            if kind == "linear" and _ == 0:
                assert int(torch.linalg.matrix_rank(dW[0, 0])) == 1
        if _ == 0:
            ref = F.conv2d(xc[1:2], conv.weight + conv.weight_diff[1, 1], conv.bias + conv.bias_diff[1, 1], padding=1)
            torch.testing.assert_close(noisy.reshape(S, B, 3, 4, 4)[1, 1], ref[0], rtol=1e-12, atol=1e-12)
    for kind, out in (("linear", 4), ("conv", 3)):
        assert 0.85 < sum(energy[kind]) / len(energy[kind]) / (out * scale ** 2) < 1.15, kind


def test_batch_mode_is_szo1s_default():
    shipped = OmegaConf.load(ROOT / "conf/learning/SZO1.yaml")  # the per-example Gramian is SZO-1's default
    assert shipped.batch_mode
    cfg = net_config("SZO1", network="conv", batch_mode=shipped.batch_mode)
    model = construct_net((3, 8, 8), 3, cfg, "cpu")
    assert all(m.batch_mode for m in model.modules() if isinstance(m, (SZO1Conv2d, SZOInfLinear)))
    assert not any(isinstance(m, SZO1Linear) for m in model.modules())  # linear layers are SZOINF batch_mode
    for kappa in (0.5, 2.0):  # any kappa under batch_mode
        construct_net(6, 3, net_config("SZO1", batch_mode=True, **{"noise.kappa": kappa}), "cpu")
    assert shipped.noise.kappa == 1.0


# --- SZO-kappa spectral shaping -------------------------------------------------------------------------

#: weight_diff of fixed SZO1 layers at kappa 1 (C^1/2) and 2 (C, no decomposition), float64.
GOLDEN = {
    ("linear", 1): dict(shape=(2, 3, 5), norm=1.98706794743672794e-03, sum=1.69993769131338381e-04, head=[
        2.69763136085870504e-04, 6.14008041293090401e-05, -2.90177074340745281e-04, -2.91604035298629629e-04,
        1.56166913601604723e-04]),
    ("linear", 2): dict(shape=(2, 3, 5), norm=1.81978063904748052e-03, sum=5.58305460832832874e-05, head=[
        1.11540256795382667e-04, 5.09788260462984465e-05, -3.67028122512088185e-04, -2.68720367428451070e-04,
        1.96974165546649510e-04]),
    ("conv", 1): dict(shape=(2, 2, 2, 3, 3), norm=1.76200808430610747e-03, sum=1.00435158876524414e-03, head=[
        4.32298340872739879e-04, 5.28004787302402940e-05, 6.60302977887697339e-05, -2.69418717877465590e-04,
        8.30995126863927412e-05]),
    ("conv", 2): dict(shape=(2, 2, 2, 3, 3), norm=1.68472450148447143e-03, sum=4.98116561599110368e-04, head=[
        4.37937411870465635e-04, 8.59605336225092276e-05, 7.77991986901690455e-05, -3.18868505697714102e-04,
        -7.13711225849794444e-06]),
}


def _weight_diff(kind, cls=None, **kw):
    gen = torch.Generator().manual_seed(7)
    sampler = NormalDistSampler(scale=1e-3, seed=11, num_samples=2)
    if kind == "linear":
        weight, inputs = torch.empty(3, 5).normal_(generator=gen), torch.empty(4, 5).normal_(generator=gen)
        layer = (cls or SZO1Linear)(in_features=5, out_features=3, bias=False, dist_sampler=sampler, **kw)
    else:
        weight, inputs = torch.empty(2, 2, 3, 3).normal_(generator=gen), torch.empty(2, 2, 5, 5).normal_(generator=gen)
        layer = (cls or SZO1Conv2d)(in_channels=2, out_channels=2, kernel_size=3, padding=1, bias=False,
                                    dist_sampler=sampler, **kw)
    layer.weight.data = weight.clone()
    layer.active = True
    layer.train()
    layer(inputs.repeat(3, *[1] * (inputs.dim() - 1)))
    return layer.weight_diff


def test_szo_kappa_one_and_two_keep_their_exact_code_paths(monkeypatch):
    # The eigh-shaped kappa = 1 probe (kept for the conv layers the eigh-free route does not cover); Gaussian
    # draws take the equivalent eigh-free G P / ||P||_F (test_shared_root_free_probe_*)
    monkeypatch.setattr("perturbatorch.learning.szo1._gaussian", lambda sampler: False)
    torch.set_default_dtype(torch.float64)
    for (kind, kappa), expect in GOLDEN.items():
        got = _weight_diff(kind, kappa=float(kappa))
        assert tuple(got.shape) == expect["shape"]
        values = [got.norm().item(), got.sum().item(), *got.flatten()[:5].tolist()]
        for value, reference in zip(values, [expect["norm"], expect["sum"], *expect["head"]]):
            assert abs(value - reference) <= 1e-12 * abs(reference), (kind, kappa)  # eigh is not bit-reproducible
    gram = (lambda a: a.T @ a)(torch.empty(16, 6).normal_(generator=torch.Generator().manual_seed(3)))
    assert torch.allclose(matpow_h(gram, 0.5), sqrtmh_robust(gram), rtol=1e-10, atol=1e-12)
    assert torch.allclose(matpow_h(gram, 1.0), gram, rtol=1e-10, atol=1e-12)


class _FixedNoise:
    """A NormalDistSampler stand-in that returns fixed noise (type checks use the real class, so patch sample)."""

    def __init__(self, noise):
        self.sampler = NormalDistSampler(scale=1.0, seed=0, num_samples=noise.shape[0])
        self.sampler.sample = lambda like, device, key=None, batch_size=None: noise.clone()


def test_shared_root_free_probe_has_the_eigh_probe_covariance_and_matches_the_unfold_formula():
    """Shared kappa = 1 probes drawn as G P / ||P||_F (P all patches of the batch, bias ones included): rows have
    covariance C / Tr C like Phi C^{1/2} / sqrt Tr C, and the conv form equals the unfolded formula."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    x, weight, bias = torch.randn(3, 2, 4, 4), torch.randn(5, 2, 3, 3), torch.randn(5)
    for stride, padding in ((1, 1), (2, 1), (1, 0)):
        P = F.unfold(x, 3, padding=padding, stride=stride).mT.reshape(-1, 18)
        P = torch.cat([P, torch.ones(len(P), 1)], 1)  # (B L, d + 1)
        out = (4 + 2 * padding - 3) // stride + 1
        noise = torch.randn(2, 3, 5, out, out)
        got = shared_root_free_conv_probe(_FixedNoise(noise).sampler, weight, bias, x, (stride,) * 2, (padding,) * 2, (1, 1))
        ref = noise.permute(0, 2, 1, 3, 4).reshape(2, 5, -1) @ P / P.norm()
        torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-14)
        rows = shared_root_free_probe(_FixedNoise(torch.eye(len(P))[None]).sampler, torch.empty(len(P), 19), P)[0]
        root = spectral_shape(P.T @ P, 1.0)
        torch.testing.assert_close(rows.T @ rows, root @ root.T)


def test_szoinf_conv_patch_statistics_by_convolution_match_the_unfolded_patches():
    from types import SimpleNamespace
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    for cin, k, stride, padding, bias in ((3, 3, 1, 1, True), (2, 3, 2, 1, True), (3, 1, 1, 0, False)):
        layer = SimpleNamespace(stride=(stride,) * 2, padding=(padding,) * 2, dilation=(1, 1),
                                weight=torch.empty(4, cin, k, k), bias=torch.empty(4) if bias else None)
        x = torch.randn(3, cin, 6, 6)
        P = F.unfold(x, k, padding=padding, stride=stride)  # (B, d, L)
        Pa = torch.cat([P, torch.ones(3, 1, P.shape[-1])], 1) if bias else P
        torch.testing.assert_close(_energy_weighted_patch_conv(layer, x, True),
                                   select_representative_patch(Pa, "energy_weighted_mean"))
        torch.testing.assert_close(_energy_weighted_patch_conv(layer, x, False), select_representative_input(
            Pa.permute(0, 2, 1).reshape(-1, Pa.shape[1]), "energy_weighted_mean"))
        for a in (torch.randn(3, cin * k * k), torch.randn(cin * k * k)):
            ref = torch.einsum("bd,bdl->bl" if a.dim() == 2 else "d,bdl->bl", a, P)
            torch.testing.assert_close(_patch_products_conv(layer, x, a), ref)


class _IdentitySampler:
    """Every draw is the identity, so a layer's weight_diff is the spectral shape it applied."""
    num_samples = 1

    def sample(self, weights, device, batch_size=None):
        return torch.eye(weights.shape[0], dtype=weights.dtype, device=device).reshape(1, *weights.shape)


def test_general_kappa_shapes_with_a_float64_gram():
    """kappa < 1 weights the smallest Gram eigenvalues strongly; a float32 decomposition cannot resolve
    eigenvalues below ~q eps32 lambda_max and changed the readout step up to x4.7. kappa 1 and 2 keep
    the float32 Gram bit for bit."""
    gen = torch.Generator().manual_seed(0)
    a, _ = torch.linalg.qr(torch.randn(64, 64, generator=gen, dtype=torch.float64))
    v, _ = torch.linalg.qr(torch.randn(96, 64, generator=gen, dtype=torch.float64))
    rows = ((a * torch.logspace(0, -3, 64, dtype=torch.float64)) @ v.T).float()  # eigenvalues 1 .. 1e-6
    channels = (torch.randn(2, 4, 6, 6, generator=torch.Generator().manual_seed(1)) *
                torch.logspace(0, -3, 4).reshape(1, 4, 1, 1)).float()
    patches = F.unfold(channels.double(), kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, 36)

    def shape(layer, x):
        layer.active = True
        layer.train()
        layer(x.repeat(2, *[1] * (x.dim() - 1)))
        return layer.weight_diff[0].reshape(layer.weight.shape[0], -1)

    def rel_err_sq(S, S_ref):  # E[update] = G S^2
        S = S.double()
        return float((S @ S - S_ref @ S_ref).norm() / (S_ref @ S_ref).norm())

    for kappa in (0.0, 0.25, 0.5, 4.0):
        S = shape(SZO1Linear(in_features=96, out_features=96, bias=False, dist_sampler=_IdentitySampler(), kappa=kappa), rows)
        assert S.dtype == torch.float32 and rel_err_sq(S, spectral_shape(rows.double().T @ rows.double(), kappa)) < 1e-4
        S = shape(SZO1Conv2d(in_channels=4, out_channels=36, kernel_size=3, padding=1, bias=False,
                             dist_sampler=_IdentitySampler(), kappa=kappa), channels)
        assert S.dtype == torch.float32 and rel_err_sq(S, spectral_shape(patches.T @ patches, kappa)) < 1e-4
    for kappa in (1.0, 2.0):
        S = shape(SZO1Linear(in_features=96, out_features=96, bias=False, dist_sampler=_IdentitySampler(),
                             kappa=kappa), rows)
        assert torch.equal(S, spectral_shape(rows.T @ rows, kappa))


# --- NTWP node signal ------------------------------------------------------------------------------------


def test_ntwp_credits_the_measured_output_change_including_upstream_noise():
    """NTWP's node signal is the measured noisy-minus-clean output of each layer. Under the simultaneous
    schedule that is the layer's own weight-noise term plus its clean weights applied to the noise
    arriving from upstream (zero for the first layer, which sees the clean input)."""
    for network in ("mlp", "conv"):
        (x, y), = batches(network, n=1)
        model = build("NTWP", network, **{"layer_schedule.mode": "simultaneous"})
        records = []
        hooks = [layer.register_forward_hook(lambda m, i, o: records.append(
                    (m, i[0].clone(), o.clone(), m.output_diff.clone(), m.weight_diff.clone(), m.bias_diff.clone()))
                    if m.training else None)
                 for layer in model._perturbed_layers]
        step(model, x, y)
        for hook in hooks:
            hook.remove()
        upstream_share = []
        for layer, inp, out, credited, weight_diff, bias_diff in records:
            K = layer.dist_sampler.num_samples
            B = inp.shape[0] // (K + 1)
            measured = out[B:].reshape(K, B, *out.shape[1:]) - out[:B]
            assert torch.equal(credited, measured), network
            noisy_in = inp[B:].reshape(K, B, *inp.shape[1:])
            upstream = noisy_in - inp[:B]
            if isinstance(layer, torch.nn.Conv2d):
                def conv(a, w, b=None):
                    return F.conv2d(a, w, b, layer.stride, layer.padding, layer.dilation, layer.groups)
                own = torch.stack([conv(noisy_in[k], weight_diff[k], bias_diff[k]) for k in range(K)])
                carried = torch.stack([conv(d, layer.weight.detach()) for d in upstream])
            else:
                own = torch.einsum("koi,kbi->kbo", weight_diff, noisy_in) + bias_diff[:, None]
                carried = upstream @ layer.weight.detach().T
            torch.testing.assert_close(measured - own, carried, rtol=1e-3, atol=1e-5, msg=lambda m: f"{network}: {m}")
            upstream_share.append(float(carried.norm() / own.norm()))
        assert upstream_share[0] == 0 and max(upstream_share) > 0.1, (network, upstream_share)


# --- edge cases --------------------------------------------------------------------------------------------


def test_zero_input_without_bias_gives_finite_zero_updates():
    for rule in ["SZO1", "SZOINF"]:
        cfg = net_config(rule, dict(type="MLP", hidden_layer_sizes=[], bias=False), K=4,
                         **{"layer_schedule.mode": "simultaneous"}, **({"batch_mode": False} if "SZOINF" in rule else {}))
        model = construct_net(6, 2, cfg, "cpu")
        value = model.train_step(torch.zeros(3, 6), torch.zeros(3, dtype=torch.long), torch.ones(3, 2),
                                 lambda o, t, d: (o - d).square().mean(-1))
        assert math.isfinite(value), rule
        assert all(torch.equal(p.grad, torch.zeros_like(p)) for p in model.parameters()), rule


def test_a_float64_model_does_not_depend_on_the_default_dtype():
    for rule in RULES:
        model = construct_net(6, 2, net_config(rule, dict(type="MLP", hidden_layer_sizes=[4], bias=True), K=4),
                              "cpu").double()
        x, desired = torch.randn(3, 6, dtype=torch.float64), torch.randn(3, 2, dtype=torch.float64)
        for _ in range(2):
            value = model.train_step(x, torch.zeros(3, dtype=torch.long), desired, lambda o, t, d: (o - d).square().mean(-1))
            assert math.isfinite(value), rule
            assert all(p.grad.dtype == torch.float64 and torch.isfinite(p.grad).all() for p in model.parameters()), rule


def test_szoinf_conv_layer_gives_the_same_step_with_and_without_the_unfold(monkeypatch):
    """Large layers take the patch statistics by convolution: same a*, output and update as the unfold path."""
    from perturbatorch.learning import szoinf
    torch.set_default_dtype(torch.float64)
    results = {}
    for name, threshold in (("conv", 0), ("unfold", float("inf"))):
        monkeypatch.setattr(szoinf, "CONV_PATCH_STATS_MIN_BYTES", threshold)
        for batch_mode in (True, False):
            torch.manual_seed(0)
            ds = NormalDistSampler(scale=1e-3, num_samples=2)
            layer = szoinf.SZOInfConv2d(3, 4, 3, stride=2, padding=1, bias=True, dist_sampler=ds,
                                        input_selection="energy_weighted_mean", batch_mode=batch_mode)
            layer.grad_clip, layer.active = 0.0, True
            layer.train()
            ds.step()
            x = torch.randn(3, 3, 7, 7)
            out = layer(x.repeat(3, 1, 1, 1))
            layer.update_grads(torch.randn(2, 3, generator=torch.Generator().manual_seed(1)))
            results[name, batch_mode] = (out, layer._a_star_aug, layer.weight.grad, layer.bias.grad)
    for batch_mode in (True, False):
        for got, ref in zip(results["conv", batch_mode], results["unfold", batch_mode]):
            torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-14)
