# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""SZO-kappa (learning=SZO1): weight perturbations shaped by the kappa-th power of the input Gramian,
per batch or per example; kappa = 1 is the paper's SZO-1, kappa = 0 recovers WP."""

import math
import torch
import torch.nn.functional as F
from . import wp
from ..dist_samplers import NormalDistSampler


def sqrtmh_robust(A, eps=1e-6):
    """
    Compute matrix square root for ill-conditioned matrices.
    1. Adds eps to diagonal for stability.
    2. Computes eigh.
    3. Masks out eigenvalues that were below threshold to maintain original sparsity/rank.
    """
    # 1. Ensure Symmetry (Crucial for eigh stability)
    A = (A + A.mH) / 2

    # 2. Add diagonal jitter (a fixed eps) to prevent LAPACK convergence failures
    eye = torch.eye(A.size(-1), device=A.device, dtype=A.dtype)
    A_stable = A + (eps * eye)

    # 3. Perform the decomposition.
    #
    # The two failure modes need distinguishing, because they call for opposite
    # responses. A non-finite gram means the *network* diverged and no linear
    # algebra will save it; a convergence failure means the decomposition is
    # struggling on a well-posed but badly conditioned matrix and is fixable.
    if not torch.isfinite(A_stable).all():
        n_bad = int((~torch.isfinite(A_stable)).sum())
        raise ValueError(
            f"gram has {n_bad}/{A_stable.numel()} non-finite entries — the "
            "network has diverged upstream of this call. Lower the learning "
            "rate or noise scale, or enable learning.grad_clip."
        )
    try:
        L, Q = torch.linalg.eigh(A_stable)
    except RuntimeError as exc:
        # cusolver's float32 syevd can fail to converge on strongly
        # rank-deficient input, which C routinely is (q x q from a batch of B,
        # so rank(C) <= B with q - B exactly-zero eigenvalues). Retry in
        # float64 on the CPU, which uses a different LAPACK path and is far
        # more tolerant. Only fires on failure, so the fast path is unchanged.
        try:
            L, Q = torch.linalg.eigh(A_stable.cpu().double())
            L = L.to(device=A.device, dtype=A.dtype)
            Q = Q.to(device=A.device, dtype=A.dtype)
        except RuntimeError:
            raise ValueError(
                f"eigh failed on a finite {tuple(A_stable.shape)} gram in both "
                f"{A_stable.dtype} on {A_stable.device} and float64 on CPU."
            ) from exc

    # 4. Create a mask based on the threshold
    # We subtract the eps we added to see the 'true' original eigenvalues
    L_original = L - eps
    threshold = L_original.max(-1).values * L.size(-1) * torch.finfo(L.dtype).eps

    # Ensure threshold is at least 0
    threshold = torch.clamp(threshold, min=0).unsqueeze(-1)

    # 5. Compute sqrt(L) but force components below threshold to zero
    # This "puts the zeros back where they should be"
    L_sqrt = torch.where(
        L_original > threshold, torch.sqrt(L_original.clamp(min=0)), 0.0
    )

    # 6. Reconstruct the matrix
    return (Q * L_sqrt.unsqueeze(-2)) @ Q.mH


def _eigh_masked(A, eps=1e-6):
    """Shared eigendecomposition for the spectral powers.

    Same conditioning strategy as :func:`sqrtmh_robust`: symmetrise, add diagonal
    jitter for LAPACK stability, then mask the eigenvalues that were below the
    rank threshold so the original rank is preserved.

    Returns:
        ``(L, Q, keep)`` with *L* the de-jittered eigenvalues clamped at zero,
        *Q* the eigenvectors, and *keep* the boolean support mask.
    """
    A = (A + A.mH) / 2
    eye = torch.eye(A.size(-1), device=A.device, dtype=A.dtype)

    try:
        L, Q = torch.linalg.eigh(A + (eps * eye))
    except RuntimeError:
        raise ValueError("eigh failed: Check if input matrix contains NaNs or Infs.")

    L = L - eps
    threshold = L.max(-1).values * L.size(-1) * torch.finfo(L.dtype).eps
    threshold = torch.clamp(threshold, min=0).unsqueeze(-1)
    return L.clamp(min=0), Q, L > threshold


def matpow_h(A, p, eps=1e-6):
    """Symmetric PSD matrix power ``A^p`` for arbitrary real ``p``.

    Generalises :func:`sqrtmh_robust`, which is the ``p=0.5`` case. Note that for
    ``p < 1`` small eigenvalues are *amplified* rather than damped, so the jitter
    and the rank mask -- harmless at ``p >= 1`` -- start to matter.

    Args:
        A: Symmetric positive semi-definite matrix.
        p: Exponent.
        eps: Diagonal jitter for decomposition stability.
    """
    L, Q, keep = _eigh_masked(A, eps)
    Lp = torch.where(keep, L.pow(p), torch.zeros_like(L))
    return (Q * Lp.unsqueeze(-2)) @ Q.mH


def spectral_shape(gram, kappa):
    """Return the normalised spectral transform ``C^{kappa/2} / Tr(C^kappa)^{1/2}``.

    ``kappa=1`` and ``kappa=2`` dispatch to their own exact code paths:

    - ``kappa=1``: ``sqrtmh_robust(C)`` normalised by ``sqrt(Tr C)``.
    - ``kappa=2``: ``C`` itself normalised by ``||C||_F`` -- **no eigendecomposition
      at all**, which is why this case must not be routed through the general path.

    Any other exponent takes the general route, where a single eigendecomposition
    serves both the power and the normaliser, since ``Tr(C^kappa) = sum_i lambda_i^kappa``.

    Args:
        gram: Activation second-moment matrix ``C``.
        kappa: Spectral exponent.
    """
    if kappa == 1.0:
        root = sqrtmh_robust(gram)
        return root / torch.sqrt(torch.trace(gram).clamp_min(torch.finfo(gram.dtype).tiny))
    if kappa == 2.0:
        return gram / torch.linalg.matrix_norm(gram, ord="fro").clamp_min(torch.finfo(gram.dtype).tiny)

    L, Q, keep = _eigh_masked(gram)
    half = torch.where(keep, L.pow(kappa / 2), torch.zeros_like(L))
    full = torch.where(keep, L.pow(kappa), torch.zeros_like(L))
    return ((Q * half.unsqueeze(-2)) @ Q.mH) / torch.sqrt(full.sum(-1).clamp_min(torch.finfo(gram.dtype).tiny))


def _pair(v):
    return tuple(v) if isinstance(v, (tuple, list)) else (v, v)


def per_sample_spectral_shape(parameter_diff, patches, kappa):
    """Shape each element's probe by its OWN patch Gramian: ``Phi_sb C_b^{kappa/2} / Tr(C_b^kappa)^{1/2}``.

    ``C_b = P_b^T P_b`` sums the L patches of sample b only, so its rank is up to
    ``min(L, d)`` rather than 1 (a linear layer's per-sample C is rank one, which
    makes kappa vacuous and SZO-1 identical to SZO-inf batch_mode; conv keeps kappa
    live). Every path works in the smaller of the two Gram spaces:

    - ``kappa=2``: no eigendecomposition. ``Phi C_b = (Phi P_b^T) P_b`` when L <= d,
      with ``||P^T P||_F = ||P P^T||_F``.
    - otherwise: one batched eigh of size ``min(L, d)``. When L < d it uses the dual
      ``C_b^{kappa/2} = P_b^T K_b^{(kappa-2)/2} P_b`` with ``K_b = P_b P_b^T``, since
      the two share their nonzero spectrum (``Tr C_b^kappa = Tr K_b^kappa``).

    The eigh runs in float64: B small rank-deficient decompositions per step are
    cheap there, and the rank mask stays honest (it decides which small eigenvalues
    count, and they matter at small kappa and under the dual route's negative power).

    Args:
        parameter_diff: ``(S, B, O, d)`` raw probes, bias column included.
        patches: ``(B, L, d)`` clean patches per sample, bias ones included.
        kappa: Spectral exponent.

    Returns:
        ``(S, B, O, d)`` shaped probes.
    """
    _, L, d = patches.shape
    tiny = torch.finfo(patches.dtype).tiny
    if kappa == 2.0:
        if L <= d:
            norm = torch.linalg.matrix_norm(patches @ patches.mT)  # (B,)
            temp = torch.einsum("sboi,bli->sbol", parameter_diff, patches)
            shaped = torch.einsum("sbol,bli->sboi", temp, patches)
        else:
            gram = patches.mT @ patches  # (B, d, d)
            norm = torch.linalg.matrix_norm(gram)
            shaped = torch.einsum("sboi,bij->sboj", parameter_diff, gram)
        return shaped / norm.clamp_min(tiny)[:, None, None]

    P = patches.double()
    dual = L < d
    ev, Q, keep = _eigh_masked(P @ P.mT if dual else P.mT @ P)
    # Exponent zeroed off the support, so the negative dual power (kappa < 2) never
    # touches a masked eigenvalue.
    exponent = (kappa - 2) / 2 if dual else kappa / 2
    mid = torch.where(keep, ev.pow(exponent), torch.zeros_like(ev))
    total = torch.where(keep, ev.pow(kappa), torch.zeros_like(ev)).sum(-1)
    transform = (Q * mid.unsqueeze(-2)) @ Q.mH
    transform = (transform / total.sqrt().clamp_min(tiny)[:, None, None]).to(patches.device, patches.dtype)
    if dual:
        temp = torch.einsum("sboi,bli->sbol", parameter_diff, patches)
        temp = torch.einsum("sbol,blm->sbom", temp, transform)
        return torch.einsum("sbom,bmi->sboi", temp, patches)
    return torch.einsum("sboi,bij->sboj", parameter_diff, transform)


#: batch_mode conv probes are kept factored (:func:`factored_per_sample_probe`) when
#: a sample has at most this fraction as many patches L as the probe has inputs d.
#: Above it the factored form saves little memory and its L x L eigh grows costly.
FACTORED_MAX_PATCH_RATIO = 0.5


def _integer_kappa(kappa):
    """Positive integer kappa: its per-element probes need no eigendecomposition (matrix powers only)."""
    return float(kappa) >= 1 and float(kappa) == int(kappa)


def _normalised_gram_power_trace(gram, kappa):
    """``(t, Tr (G / t)^kappa)`` for a batch of PSD Gramians G (B, n, n), t = Tr G, integer kappa.

    Working with G / t keeps every power O(1), so float32 stays accurate. Tr A^k = sum(A^a * A^b)
    with a + b = k (A symmetric), so kappa <= 3 costs at most one matmul.
    """
    tiny = torch.finfo(gram.dtype).tiny
    t = gram.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(tiny)
    g = gram / t[:, None, None]
    k = int(kappa)
    a, b = (k + 1) // 2, k // 2
    pa = torch.linalg.matrix_power(g, a)
    pb = torch.linalg.matrix_power(g, b) if b else None
    trace = (pa * pb).sum((-2, -1)) if pb is not None else pa.diagonal(dim1=-2, dim2=-1).sum(-1)
    return t, trace.clamp_min(tiny)


def _chunked_noise_times_patches(dist_sampler, weights, patches, max_bytes=256 * 2**20):
    """``Z_sb P_b^T`` (S, B, O, L) for dense Gaussian Z_sb (O, d): rows N(0, scale^2 K_b), K_b = P_b P_b^T.

    Z is drawn a chunk of examples at a time (a distinct sampler key per chunk, since a key and step fix
    the draw), so the (S, B, O, d) tensor never exists at once.
    """
    B, L, d = patches.shape
    O, S = weights.shape[0], dist_sampler.num_samples
    chunk = max(1, int(max_bytes // max(1, S * O * d * patches.element_size())))
    like = torch.empty((O, d), device="meta", dtype=weights.dtype)
    out = []
    for c, start in enumerate(range(0, B, chunk)):
        part = patches[start:start + chunk]
        # An extra stream of this weight per chunk; a (parameter id, offset) key, so a checkpoint can name it
        z = dist_sampler.sample(like, weights.device, key=(id(weights), 1 + c), batch_size=len(part))  # (S, b, O, d)
        out.append(z.to(part.dtype) @ part.mT.unsqueeze(0))
    return torch.cat(out, dim=1)


def factored_per_sample_probe(dist_sampler, weights, patches, kappa):
    """Per-element SZO-1 probes in factored form, ``Delta W_sb = Y_sb P_b``.

    With L < d, :func:`per_sample_spectral_shape` gives ``Phi_sb P_b^T M_b P_b``
    (its dual route), so ``Phi_sb`` enters only through ``Z_sb = Phi_sb P_b^T``. For
    Gaussian ``Phi`` the rows of ``Z_sb`` are ``N(0, scale^2 K_b)`` with
    ``K_b = P_b P_b^T``, as are those of ``G_sb K_b^{1/2}`` for standard (O, L) noise
    ``G``. Drawing that instead gives

        Y_sb = G_sb K_b^{(kappa-1)/2} / Tr(K_b^kappa)^{1/2}

    (exponents zeroed off the support, as in the dense route): the same probe
    distribution, different draws. The (S, B, O, d) probes are never formed; the
    output perturbation is ``Y_sb K_b`` and the update ``sum c_sb Y_sb P_b``.

    Args:
        dist_sampler: A :class:`NormalDistSampler`.
        weights: The conv weight; keys the draw's seed like the dense weight noise.
        patches: ``(B, L, d)`` clean patches per sample, bias ones included.
        kappa: Spectral exponent.

    Returns:
        ``(Y, K)``: coefficients (S, B, O, L) and patch Gramians (B, L, L).
    """
    _, L, _ = patches.shape
    tiny = torch.finfo(patches.dtype).tiny
    # (S, B, O, L) scaled noise; a meta tensor supplies the shape and dtype.
    like = torch.empty((weights.shape[0], L), device="meta", dtype=weights.dtype)
    even_integer = _integer_kappa(kappa) and int(kappa) % 2 == 0  # starts from dense (O, d) noise instead
    noise = None if even_integer else dist_sampler.sample(like, weights.device, key=id(weights),
                                                          batch_size=len(patches))
    if kappa == 1.0:
        # K_b^0 is the projector onto range(P_b), which fixes P_b: Y_sb = G_sb / ||P_b||_F, no eigh.
        # An all-zero example (no bias column) gets a zero probe instead of noise / 0
        norm = patches.flatten(1).norm(dim=1)
        norm = torch.where(norm > 0, norm, torch.inf)
        return noise / norm[None, :, None, None], patches @ patches.mT
    if _integer_kappa(kappa):
        # Integer kappa without an eigh. Odd kappa = 2m + 1: Y = G K^m (rows of Y P: P^T K^2m P = C^kappa).
        # Even kappa = 2m: Y = (Z P^T) K^(m-1) with dense Z, whose rows already carry K^(1/2) in distribution.
        # With K = t K^ (t = Tr K): Y = base K^^j t^(j - kappa/2) / Tr(K^^kappa)^(1/2).
        gram = patches @ patches.mT
        t, trace = _normalised_gram_power_trace(gram, kappa)
        k, m = int(kappa), int(kappa) // 2
        if k % 2:
            base, j = noise, m
        else:
            base, j = _chunked_noise_times_patches(dist_sampler, weights, patches), m - 1
        if j:
            base = base @ torch.linalg.matrix_power(gram / t[:, None, None], j).unsqueeze(0)
        nonzero = gram.diagonal(dim1=-2, dim2=-1).sum(-1) > 0
        scale = torch.where(nonzero, t.pow(j - k / 2) / trace.sqrt(), 0.0)  # all-zero example: zero probe
        return base * scale[None, :, None, None], gram
    # Float64 eigh as in per_sample_spectral_shape.
    P = patches.double()
    gram = P @ P.mT
    ev, Q, keep = _eigh_masked(gram)
    mid = torch.where(keep, ev.pow((kappa - 1) / 2), torch.zeros_like(ev))
    total = torch.where(keep, ev.pow(kappa), torch.zeros_like(ev)).sum(-1)
    root = (Q * mid.unsqueeze(-2)) @ Q.mH / total.sqrt().clamp_min(tiny)[:, None, None]
    root = root.to(patches.device, patches.dtype)
    return noise @ root.unsqueeze(0), gram.to(patches.device, patches.dtype)


def _gaussian(dist_sampler):
    """The eigh-free probe draws rely on the Gaussian sampler (tests swap in fixed-noise stand-ins)."""
    return type(dist_sampler) is NormalDistSampler


def shared_root_free_probe(dist_sampler, weights, rows):
    """Shared kappa=1 probes ``Phi C^{1/2} / Tr(C)^{1/2}`` (batch Gramian ``C = rows^T rows``) without an eigh.

    The rows of ``G R / ||R||_F`` for standard (O, N) noise ``G`` are ``N(0, scale^2 C / Tr C)``, the
    distribution of the eigh-shaped probe. ``rows`` is (N, d [+ 1]), bias ones included; returns
    (S, O, d [+ 1]).
    """
    like = torch.empty((weights.shape[0], rows.shape[0]), device="meta", dtype=weights.dtype)
    noise = dist_sampler.sample(like, weights.device, key=id(weights))  # (S, O, N)
    return (noise @ rows) / rows.norm().clamp_min(torch.finfo(rows.dtype).tiny)


def shared_root_free_conv_probe(dist_sampler, weights, biases, clean, stride, padding, dilation):
    """Conv form of :func:`shared_root_free_probe` over all patches of the batch, without unfolding them.

    ``G P`` summed over the batch's patches is the weight gradient of the clean conv for output gradient
    ``G`` (one Gaussian per output position); ``||P||_F^2`` is a box filter over ``sum_c x^2`` (plus one
    per patch for the bias column). Returns (S, O, C kH kW [+ 1]).
    """
    conv_kw = dict(stride=stride, padding=padding, dilation=dilation)
    kernel = weights.shape[2:]
    sq = F.conv2d(clean.pow(2).sum(1, keepdim=True), clean.new_ones(1, 1, *kernel), **conv_kw)  # (B, 1, H', W')
    norm2 = sq.sum() + (sq.numel() if biases is not None else 0)
    like = torch.empty((weights.shape[0], *sq.shape[-2:]), device="meta", dtype=weights.dtype)
    noise = dist_sampler.sample(like, weights.device, key=id(weights), batch_size=len(clean))  # (S, B, O, H', W')
    noise.mul_(norm2.rsqrt())
    probes = torch.stack([torch.nn.grad.conv2d_weight(clean, weights.shape, g, **conv_kw).flatten(1) for g in noise])
    if biases is not None:
        probes = torch.cat([probes, noise.sum((1, 3, 4)).unsqueeze(-1)], dim=-1)
    return probes


def input_gram(rows, kappa):
    """Input Gramian ``rows^T rows`` in the precision :func:`spectral_shape` needs.

    ``kappa=1`` and ``kappa=2`` keep the prevailing precision; neither is sensitive to
    the smallest eigenvalues. Every other exponent takes float64: ``kappa < 1`` weights
    them strongly (``kappa=0`` counts each kept one equally), so the rank mask sets the
    step size. A float32 Gramian cannot resolve eigenvalues below ~``q * eps32 * lambda_max``
    -- decomposing it in float32 drops real ones, decomposing it in float64 keeps
    rounding noise. Forming the product itself in float64 from the (float32) rows keeps
    both the true rank and the small eigenvalues.
    """
    if kappa in (1.0, 2.0):
        return rows.T @ rows
    rows = rows.double()
    return rows.T @ rows


class SZO1LinearFunc(torch.autograd.Function):
    """SZO-kappa linear layer, per-batch credit: one weight probe per draw, shaped by the batch's input Gramian."""

    @staticmethod
    def forward(
        ctx,
        input,
        weights,
        biases,
        dist_sampler,
        kappa=1.0,
    ):
        num_samples = dist_sampler.num_samples
        batch_width = len(input) // (num_samples + 1)

        output = torch.mm(input, weights.t())
        if biases is not None:
            output += biases

        # One probe shared by the batch. A per-element probe would be shaped by
        # the element's own rank-one C_b, which is SZOINF batch_mode (conversion).
        # At kappa=1 with Gaussian noise the shaped probe is drawn
        # directly (shared_root_free_probe), so the raw draw is skipped.
        root_free = kappa == 1.0 and _gaussian(dist_sampler)
        weight_diff = bias_diff = scaled_bias_diff = None
        if not root_free:
            weight_diff = dist_sampler.sample(weights, weights.device)
            if biases is not None:
                bias_diff = dist_sampler.sample(biases, biases.device)

        # Input Gramian computed on the clean batch (precision: see input_gram).
        clean_input = input[:batch_width]
        if biases is not None:
            # Add a one to the input for bias handling (augmented matrix trick)
            augmented_input = torch.cat(
                [clean_input, torch.ones(batch_width, 1, device=input.device, dtype=clean_input.dtype)], dim=1
            )
        else:
            augmented_input = clean_input
        if root_free:
            scaled_parameter_diff = shared_root_free_probe(dist_sampler, weights, augmented_input)
        else:
            parameter_diff = weight_diff
            if bias_diff is not None:
                parameter_diff = torch.cat(
                    [parameter_diff, bias_diff.unsqueeze(-1)], dim=-1
                )  # (num_samples, num_weight + num_biases)

            gram = input_gram(augmented_input, kappa)
            # Apply spectral transformation to Gramian (see spectral_shape for the
            # kappa=1 / kappa=2 exact paths and the general continuum).
            gram_transform = spectral_shape(gram, kappa).to(augmented_input.dtype)
            scaled_parameter_diff = torch.einsum("noi,ik->nok", parameter_diff, gram_transform)
        in_dim = weights.shape[1]
        scaled_weight_diff = scaled_parameter_diff[..., :in_dim].reshape(num_samples, *weights.shape)
        if biases is not None:
            scaled_bias_diff = scaled_parameter_diff[..., in_dim:].reshape(num_samples, *biases.shape)
        output_diff = torch.einsum(
            "nij, nbj->nbi",
            scaled_weight_diff,
            input[batch_width:].reshape(num_samples, batch_width, *input.shape[1:]),
        )
        if scaled_bias_diff is not None:
            output_diff += scaled_bias_diff.unsqueeze(1)

        output[batch_width:] += output_diff.reshape(
            num_samples * batch_width, *output.shape[1:]
        )

        return output, scaled_weight_diff, scaled_bias_diff, output_diff

    @staticmethod
    def backward(ctx, grad_output, grad_scaled_weight_diff, grad_scaled_bias_diff, grad_output_diff):
        # forward inputs: input, weights, biases, dist_sampler, kappa
        return None, None, None, None, None


class SZO1Linear(wp.WPLinear):
    """SZO-kappa linear layer (per-batch credit; per-sample credit is SZOInfLinear(batch_mode=True))."""

    def __init__(self, *args, kappa=1.0, batch_mode: bool = False, **kwargs):
        if batch_mode:
            # A per-element C_b = x_b x_b^T is rank one: for every kappa the probe is
            # (Phi x̂_b) x̂_b^T, i.e. SZOINF's. convert_model builds that layer instead.
            raise ValueError("SZO1Linear batch_mode is SZOInfLinear(batch_mode=True); construct that")
        super().__init__(*args, **kwargs)
        self.kappa = float(kappa)

    @torch.no_grad()
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.training and self.active:
            (
                output,
                weight_diff,
                bias_diff,
                output_diff,
            ) = SZO1LinearFunc.apply(
                input,
                self.weight,
                self.bias,
                self.dist_sampler,
                self.kappa,
            )

            self.weight_diff = weight_diff
            self.bias_diff = bias_diff
            self.output_diff = None
            self.clean_input = input[
                : (output.shape[0] // (self.dist_sampler.num_samples + 1))
            ]
            # Awareness readout weights arrive after the forward (receive_awareness); linear: no positions
            self.readout_weights, self._readout_positions = None, None
        else:
            output = F.linear(input, self.weight, self.bias)
        return output

    def get_normalization_values(self):
        assert self.weight_diff is not None, "weight_diff has not been computed"
        wd = self.weight_diff
        square_sum = (wd**2).reshape(wd.shape[0], -1).sum(-1)[:, None]  # (S, 1)
        if self.bias is not None:
            bd = self.bias_diff
            square_sum += (bd**2).reshape(bd.shape[0], -1).sum(-1)[:, None]

        # For SZO1, the perturbation is scaled such that each output channel
        # has a variance of epsilon^2, so the effective number of parameters is k_out.
        n_params = self.weight.shape[0]
        return square_sum, n_params


class SZO1ConvFunc(torch.autograd.Function):
    """SZO-kappa conv layer: weight probes shaped by the patch Gramian (dense route).

    Per-batch credit shapes one probe by the batch's patch Gramian; batch_mode (per-sample
    credit) shapes one probe per element by its own. SZO1Conv2d sends batch_mode with
    Gaussian noise and integer kappa to its eigh-free routes first."""

    @staticmethod
    def forward(
        ctx,
        input,
        weights,
        biases,
        stride,
        padding,
        dilation,
        groups,
        dist_sampler,
        kappa=1.0,
        batch_mode=False,
    ):
        num_samples = dist_sampler.num_samples
        batch_width = len(input) // (num_samples + 1)

        # batch_mode draws an independent kernel perturbation per batch element
        # and shapes it by that element's own patch Gramian C_b.
        bs = batch_width if batch_mode else None
        # The shared kappa=1 probe with Gaussian noise is drawn directly
        # (shared_root_free_conv_probe), from the batch's patches without unfolding
        # them, so the raw draw is skipped.
        shared_root_free = (not batch_mode and kappa == 1.0 and groups == 1
                            and not isinstance(padding, str) and _gaussian(dist_sampler))
        weight_diff = bias_diff = scaled_bias_diff = None
        if not shared_root_free:
            weight_diff = dist_sampler.sample(weights, weights.device, batch_size=bs)
            if biases is not None:
                bias_diff = dist_sampler.sample(biases, biases.device, batch_size=bs)

        # Input Gramian based on convolution input patches from clean batch.
        _clean = input[:batch_width]
        unfolded = None if shared_root_free else F.unfold(
            _clean,
            kernel_size=weights.shape[2:],
            dilation=dilation,
            padding=padding,
            stride=stride,
        )
        # unfolded shape: [batch_width, in_channels*kernel_h*kernel_w, num_patches]
        if not batch_mode and not shared_root_free:
            patches = unfolded.permute(0, 2, 1).reshape(-1, unfolded.shape[1])
            if biases is not None:
                patches = torch.cat(
                    [patches, torch.ones(patches.shape[0], 1, device=input.device)],
                    dim=1,
                )

        # Multiply each sampled weight diff by the spectral transform of the input Gramian along the in-dimension
        in_dim = weights.shape[1] * weights.shape[2] * weights.shape[3]
        lead = (num_samples, batch_width) if batch_mode else (num_samples,)
        if not shared_root_free:
            parameter_diff = weight_diff.reshape(*lead, weights.shape[0], in_dim)

        if bias_diff is not None:
            parameter_diff = torch.cat(
                [parameter_diff, bias_diff.unsqueeze(-1)], dim=-1
            )  # (num_samples, [batch,] num_outputs, num_inputs + 1)

        # Apply spectral transformation to Gramian (see spectral_shape for the
        # kappa=1 / kappa=2 exact paths and the general continuum).
        if shared_root_free:
            scaled_parameter_diff_flat = shared_root_free_conv_probe(
                dist_sampler, weights, biases, _clean, stride, padding, dilation)
        elif batch_mode:
            # One Gramian per element: (B, L, d [+ 1]) patches of sample b only.
            sample_patches = unfolded.mT
            if biases is not None:
                sample_patches = torch.cat(
                    [sample_patches, sample_patches.new_ones(*sample_patches.shape[:2], 1)], dim=-1
                )
            scaled_parameter_diff_flat = per_sample_spectral_shape(
                parameter_diff, sample_patches, kappa
            )
        elif kappa == 2.0:
            # parameter_diff @ (P^T P) = (parameter_diff @ P^T) @ P  (associativity)
            # ||P^T P||_F = ||P P^T||_F (same singular-value spectrum).
            # Use whichever Gramian form is smaller to avoid large intermediates:
            #   N <= d  →  two-step through N-dim space (avoids d×d materialization)
            #   N >  d  →  standard d×d Gramian (avoids K×C_out×N intermediate)
            N, d = patches.shape
            if N <= d:
                norm_factor = (patches @ patches.T).norm("fro")  # (N, N)
                temp = torch.einsum("noi,in->non", parameter_diff, patches.T)
                scaled_parameter_diff_flat = torch.einsum("non,ni->noi", temp, patches) / norm_factor
            else:
                gram = patches.T @ patches  # (d, d)
                norm_factor = gram.norm("fro")
                scaled_parameter_diff_flat = torch.einsum(
                    "noi,ij->noj", parameter_diff, gram / norm_factor
                )
        else:
            # kappa == 1.0 exact path and the general continuum: full d×d Gramian.
            gram = input_gram(patches, kappa)
            gram_transform = spectral_shape(gram, kappa).to(patches.dtype)
            scaled_parameter_diff_flat = torch.einsum("noi,ij->noj", parameter_diff, gram_transform)

        output_1 = F.conv2d(
            input[:batch_width],
            weights,
            bias=biases,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
        scaled_weight_diff = scaled_parameter_diff_flat[..., :in_dim].reshape(
            *lead, *weights.shape
        )
        if biases is not None:
            scaled_bias_diff = scaled_parameter_diff_flat[..., in_dim:].reshape(
                *lead, *biases.shape
            )

        # One standard convolution per probe. batch_mode instead folds (probe,
        # example) into groups for one call (reshapes are views, no permute);
        # layer-level groups > 1 unsupported there.
        if batch_mode:
            assert groups == 1, "batch_mode conv requires groups=1"
            c_in, c_out = input.shape[1], weights.shape[0]
            n_groups = num_samples * batch_width
            grouped_input = input[batch_width:].reshape(
                1, n_groups * c_in, *input.shape[2:]
            )
            grouped_weights = (
                weights.unsqueeze(0).unsqueeze(0) + scaled_weight_diff
            ).reshape(n_groups * c_out, *weights.shape[1:])
            grouped_biases = (
                (biases.unsqueeze(0).unsqueeze(0) + scaled_bias_diff).reshape(-1)
                if biases is not None
                else None
            )
            output_noisy = F.conv2d(
                grouped_input,
                grouped_weights,
                bias=grouped_biases,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=n_groups,
            ).reshape(num_samples * batch_width, *output_1.shape[1:])
        else:
            noisy_list = []
            for k in range(num_samples):
                b_k = (biases + scaled_bias_diff[k]) if scaled_bias_diff is not None else biases
                noisy_list.append(F.conv2d(
                    input[batch_width * (k + 1) : batch_width * (k + 2)],
                    weights + scaled_weight_diff[k],
                    bias=b_k,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                ))
            output_noisy = torch.cat(noisy_list, dim=0)

        output_diff = (
            output_noisy.reshape(num_samples, batch_width, *output_1.shape[1:])
            - output_1.unsqueeze(0)
        )
        output = torch.cat([output_1, output_noisy], dim=0)

        return output, scaled_weight_diff, scaled_bias_diff, output_diff

    @staticmethod
    def backward(ctx, grad_output, grad_scaled_weight_diff, grad_scaled_bias_diff, grad_output_diff):
        # forward inputs: input, weights, biases, stride, padding, dilation,
        # groups, dist_sampler, kappa, batch_mode
        return None, None, None, None, None, None, None, None, None, None


class SZO1Conv2d(wp.WPConv2d):
    """SZO-kappa conv layer, per-batch or (batch_mode) per-sample credit."""
    def __init__(
        self,
        *args,
        dist_sampler: NormalDistSampler = None,
        kappa=1.0,
        batch_mode: bool = False,
        **kwargs,
    ) -> None:
        super(SZO1Conv2d, self).__init__(*args, batch_mode=batch_mode, **kwargs)
        self.dist_sampler = dist_sampler
        self.kappa = float(kappa)
        # batch_mode: one kernel perturbation per element, shaped by that element's
        # own patch Gramian C_b (rank up to min(L, d)).
        # batch_mode keeps few-patch probes factored (factored_per_sample_probe):
        # Delta W_sb = probe_coef[s, b] @ probe_patches[b]; False forces dense probes.
        self.factored_probes = True
        self.probe_coef = self.probe_patches = self.probe_gram = None

    @torch.no_grad()
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.training and self.active:
            factored = SZO1Conv2d._factored_forward(self, input) if self.batch_mode else None
            root = SZO1Conv2d._root_forward(self, input) if self.batch_mode and factored is None else None
            if factored is not None:
                output, output_diff = factored
                weight_diff = bias_diff = None
            elif root is not None:
                output, weight_diff, bias_diff, output_diff = root
                self.probe_coef = self.probe_patches = self.probe_gram = None
            else:
                output, weight_diff, bias_diff, output_diff = SZO1ConvFunc.apply(
                    input,
                    self.weight,
                    self.bias,
                    self.stride,
                    self.padding,
                    self.dilation,
                    self.groups,
                    self.dist_sampler,
                    self.kappa,
                    self.batch_mode,
                )
                self.probe_coef = self.probe_patches = self.probe_gram = None

            self.weight_diff = weight_diff
            self.bias_diff = bias_diff
            self.output_diff = None
            self.clean_input = input[
                : (output.shape[0] // (self.dist_sampler.num_samples + 1))
            ]
            # Awareness: s^2 averaged over positions, weighted by each probe's own Delta y^2
            # (output_diff is Delta W x when only this layer is perturbed, as in a sequential schedule)
            self.readout_weights = None
            self._readout_positions = output_diff.flatten(3).pow(2) if self.act_readout else None
        else:
            output = F.conv2d(
                input,
                self.weight,
                self.bias,
                self.stride,
                self.padding,
                self.dilation,
                self.groups,
            )

        return output

    def _factored_forward(self, input):
        """batch_mode forward with factored probes, or ``None`` where it does not apply.

        Applies to Gaussian noise (the factored draw relies on it) and
        layers with few patches per sample (``FACTORED_MAX_PATCH_RATIO``). Sets
        ``probe_coef`` (S, B, O, L), ``probe_patches`` (B, L, d) and ``probe_gram``
        (B, L, L), and returns ``(output, output_diff)`` as the dense route would.
        """
        sampler = self.dist_sampler
        if not (self.factored_probes and self.groups == 1 and _gaussian(sampler)):
            return None
        num_samples = sampler.num_samples
        batch_width = len(input) // (num_samples + 1)

        def unfold(x):
            # (B, L, d [+ 1]) patches, in the precision the dense route shapes with.
            patches = F.unfold(x, kernel_size=self.weight.shape[2:], dilation=self.dilation,
                               padding=self.padding, stride=self.stride).mT
            if self.bias is not None:
                patches = torch.cat([patches, patches.new_ones(*patches.shape[:2], 1)], dim=-1)
            return patches

        # Decide from the shapes before unfolding: the (B, L, d) patches are the largest tensor here.
        H, W = input.shape[-2:]
        k, st, pd, dl = (_pair(v) for v in (self.weight.shape[2:], self.stride, self.padding, self.dilation))
        L = math.prod((n + 2 * p - q * (kk - 1) - 1) // s + 1 for n, kk, s, p, q in zip((H, W), k, st, pd, dl))
        if L > FACTORED_MAX_PATCH_RATIO * (self.weight[0].numel() + (self.bias is not None)):
            return None
        patches = unfold(input[:batch_width])
        coef, gram = factored_per_sample_probe(sampler, self.weight, patches, self.kappa)

        def conv(x):
            return F.conv2d(x, self.weight, bias=self.bias, stride=self.stride,
                            padding=self.padding, dilation=self.dilation)

        output_1 = conv(input[:batch_width])
        out_shape = (num_samples, *output_1.shape)
        noisy_input = input[batch_width:].reshape(num_samples, *input[:batch_width].shape)
        if getattr(self, "noisy_rows_are_clean", False) or torch.equal(noisy_input, input[:batch_width].expand_as(noisy_input)):
            # Only this layer perturbs: the noisy rows are the clean ones, so
            # Delta W_sb x_b = Y_sb P_b P_b^T = Y_sb K_b and no noisy conv is needed.
            output_diff = (coef @ gram).reshape(out_shape).to(output_1.dtype)
            output_noisy = output_1 + output_diff
        else:
            # Upstream noise reached these rows: Delta W_sb x~_sb = Y_sb P_b P~_sb^T.
            output_noisy = torch.stack([
                conv(x) + (coef[s] @ (patches @ unfold(x).mT)).reshape(output_1.shape).to(output_1.dtype)
                for s, x in enumerate(noisy_input)
            ])
            output_diff = output_noisy - output_1

        self.probe_coef, self.probe_patches, self.probe_gram = coef, patches, gram
        output = torch.cat([output_1, output_noisy.reshape(-1, *output_1.shape[1:])], dim=0)
        return output, output_diff

    def _root_forward(self, input):
        """batch_mode, integer-kappa forward with dense probes drawn without an eigendecomposition.

        kappa = 1: ``Delta W_sb = G_sb P_b / ||P_b||_F`` with G_sb (O, L) standard Gaussian (times the
        noise scale): its rows have covariance ``C_b / Tr C_b``, the distribution of the dense
        ``Phi_sb C_b^{1/2} / Tr(C_b)^{1/2}``. Larger integer kappa multiplies that base (odd kappa) or
        dense Gaussian kernels (even kappa) by powers of C_b, as convolutions. Applies to Gaussian noise
        and groups = 1; returns ``None`` elsewhere (and for non-integer kappa).
        """
        sampler = self.dist_sampler
        if not (_integer_kappa(self.kappa) and self.groups == 1 and _gaussian(sampler)):
            return None
        num_samples = sampler.num_samples
        batch_width = len(input) // (num_samples + 1)
        clean = input[:batch_width]
        conv_kw = dict(stride=self.stride, padding=self.padding, dilation=self.dilation)
        output_1 = F.conv2d(clean, self.weight, bias=self.bias, **conv_kw)
        B, C = clean.shape[:2]
        O, kernel = self.weight.shape[0], self.weight.shape[2:]
        L = output_1.shape[-2] * output_1.shape[-1]
        x_groups = clean.reshape(1, B * C, *clean.shape[-2:])
        k_int, m = int(self.kappa), int(self.kappa) // 2
        if k_int == 1:
            # ||P_b||_F^2 = sum over output positions of the squared patch: a box filter over sum_c x^2
            box = clean.new_ones(1, 1, *kernel)
            t = F.conv2d(clean.pow(2).sum(1, keepdim=True), box, **conv_kw).sum((1, 2, 3))
            if self.bias is not None:
                t = t + L
            scale, trace = torch.where(t > 0, t, torch.inf).rsqrt(), None  # all-zero example: zero probe
        else:
            t, trace = self._patch_gram_power_trace(clean, k_int)
        if k_int % 2:
            # Odd kappa = 2m + 1: start from G_sb P_b (one Gaussian per output position) ...
            like = torch.empty((O, *output_1.shape[-2:]), device="meta", dtype=self.weight.dtype)
            noise = sampler.sample(like, self.weight.device, key=id(self.weight),
                                   batch_size=batch_width)  # (S, B, O, H', W')
            if k_int == 1:
                noise.mul_(scale[None, :, None, None, None])
            bias_diff = noise.sum((-2, -1)) if self.bias is not None else None  # the ones column of P_b
            # G_sb P_b is the weight gradient of example b's conv for output gradient G_sb: all (s, b) in one
            # grouped call (group b: C inputs, S*O outputs), no unfold
            grad_out = noise.transpose(0, 1).reshape(1, B * num_samples * O, *output_1.shape[-2:])
            del noise
            kernels = torch.nn.grad.conv2d_weight(x_groups, (B * num_samples * O, C, *kernel), grad_out,
                                                  groups=B, **conv_kw)
            del grad_out
            powers = m
        else:
            # ... even kappa = 2m: from dense Gaussian kernels Z_sb (bias column included)
            like = torch.empty((O, C * math.prod(kernel) + (self.bias is not None)), device="meta",
                               dtype=self.weight.dtype)
            z = sampler.sample(like, self.weight.device, key=id(self.weight),
                               batch_size=batch_width)  # (S, B, O, d [+ 1])
            kernels = z[..., :C * math.prod(kernel)].transpose(0, 1).reshape(B * num_samples * O, C, *kernel)
            bias_diff = z[..., -1].contiguous() if self.bias is not None else None
            del z
            powers = m
        if k_int > 1:
            # ... then multiply by C^ = C / t, m times: W C = (W P^T) P is a grouped conv followed by
            # conv2d_weight; the bias column adds Delta b to every position and collects sum_l y_l
            for _ in range(powers):
                y = F.conv2d(x_groups, kernels, groups=B, **conv_kw)  # (1, B*S*O, H', W')
                y = y.view(B, num_samples, O, *y.shape[-2:])
                if bias_diff is not None:
                    y = y + bias_diff.transpose(0, 1)[..., None, None]
                y = y / t[:, None, None, None, None]
                bias_diff = y.sum((-2, -1)).transpose(0, 1) if bias_diff is not None else None
                kernels = torch.nn.grad.conv2d_weight(x_groups, kernels.shape, y.reshape(1, -1, *y.shape[-2:]),
                                                      groups=B, **conv_kw)
            # Delta W = base C^^m t^(m - kappa/2) / Tr(C^^kappa)^(1/2); the odd base G P carries t^(1/2)
            factor = t.pow(m - k_int / 2) / trace.sqrt()
            kernels = (kernels.view(B, num_samples * O, -1) * factor[:, None, None]).view(kernels.shape)
            if bias_diff is not None:
                bias_diff = bias_diff * factor[None, :, None]
        weight_diff = kernels.view(B, num_samples, *self.weight.shape).transpose(0, 1)
        output = output_1.new_empty(num_samples + 1, *output_1.shape)
        output[0] = output_1
        noisy_input = input[batch_width:].reshape(num_samples, *clean.shape)
        if getattr(self, "noisy_rows_are_clean", False) or torch.equal(noisy_input, clean.expand_as(noisy_input)):
            # Only this layer perturbs: every probe of example b sees the clean x_b, so one grouped conv
            # (group b: C inputs, S*O outputs) gives all S output perturbations without repeating x_b
            diff = F.conv2d(x_groups, kernels, groups=B, **conv_kw)
            output[1:] = diff.view(B, num_samples, *output_1.shape[1:]).transpose(0, 1)
            del diff
            if bias_diff is not None:
                output[1:] += bias_diff[..., None, None]
            output[1:] += output_1
        else:
            n_groups = num_samples * batch_width
            grouped_weights = (self.weight + weight_diff).reshape(n_groups * O, *self.weight.shape[1:])
            grouped_biases = (self.bias + bias_diff).reshape(-1) if self.bias is not None else None
            output[1:] = F.conv2d(input[batch_width:].reshape(1, n_groups * input.shape[1], *input.shape[2:]),
                                  grouped_weights, bias=grouped_biases, groups=n_groups,
                                  **conv_kw).view(num_samples, *output_1.shape)
        # Delta y is only read by the awareness readout weights
        output_diff = output[1:] - output_1 if self.act_readout else None
        return output.view(-1, *output_1.shape[1:]), weight_diff, bias_diff, output_diff

    def _patch_gram_power_trace(self, clean, kappa, max_bytes=256 * 2**20):
        """``(t_b, Tr (C_b / t_b)^kappa)`` per example, t_b = Tr C_b, from the smaller of the two Gramians.

        The patches are unfolded a chunk of examples at a time to bound memory (only kappa != 1 needs this).
        """
        conv_kw = dict(stride=self.stride, padding=self.padding, dilation=self.dilation)
        B = len(clean)
        per_example = clean[0].numel() * math.prod(self.weight.shape[2:]) * clean.element_size()
        chunk = max(1, int(max_bytes // max(1, per_example)))
        ts, traces = [], []
        for start in range(0, B, chunk):
            P = F.unfold(clean[start:start + chunk], kernel_size=self.weight.shape[2:], **conv_kw)  # (b, d, L)
            if self.bias is not None:
                P = torch.cat([P, P.new_ones(P.shape[0], 1, P.shape[-1])], dim=1)
            gram = P @ P.mT if P.shape[1] <= P.shape[2] else P.mT @ P
            t, trace = _normalised_gram_power_trace(gram, kappa)
            ts.append(t); traces.append(trace)
        return torch.cat(ts), torch.cat(traces)

    def dense_probes(self):
        """This step's ``(weight_diff, bias_diff)``, formed from factored probes if need be.

        Materialises the (S, B, *weight.shape) probes, so for tests and small layers.
        """
        if self.probe_coef is None:
            return self.weight_diff, self.bias_diff
        flat = self.probe_coef @ self.probe_patches.unsqueeze(0)  # (S, B, O, d)
        in_dim = self.weight[0].numel()
        weight_diff = flat[..., :in_dim].reshape(*flat.shape[:2], *self.weight.shape)
        return weight_diff, flat[..., in_dim] if self.bias is not None else None

    def _probe_mean(self, credit, axes):
        if self.probe_coef is None:
            return super()._probe_mean(credit, axes)
        # sum_b c_sb Y_sb P_b as one (S, O, B L) @ (B L, d) product per probe.
        coef, patches = self.probe_coef, self.probe_patches
        S, B, O, L = coef.shape
        weighted = wp._expand(credit, coef) * coef
        flat = weighted.permute(0, 2, 1, 3).reshape(S, O, B * L) @ patches.reshape(B * L, -1)
        if tuple(axes) == (0, 1):
            flat = flat.sum(0) / (S * B)
        else:
            raise ValueError(f"factored SZO1 probes average over (0, 1), not {axes}")
        in_dim = self.weight[0].numel()
        weight_grad = flat[..., :in_dim].reshape(*flat.shape[:-2], *self.weight.shape)
        return weight_grad, flat[..., in_dim] if self.bias is not None else None

    def get_normalization_values(self):
        if self.probe_coef is not None:
            # ||Y_sb P_b||_F^2 = tr(Y_sb K_b Y_sb^T), weight and bias together: (S, B)
            coef = self.probe_coef
            return (coef * (coef @ self.probe_gram)).sum((-2, -1)), self.weight.shape[0]
        assert self.weight_diff is not None, "weight_diff has not been computed"
        wd = self.weight_diff
        # (S, 1) normally; (S, B) under batch_mode, where each element carries its
        # own probe and must be normalised by that probe's own energy (collapsing
        # to (S, 1) would sum B probes into one divisor, shrinking the estimate B-fold).
        lead = 2 if self.batch_mode else 1
        square_sum = (wd**2).reshape(*wd.shape[:lead], -1).sum(-1)
        if lead == 1:
            square_sum = square_sum[:, None]
        if self.bias is not None:
            bd = self.bias_diff
            bias_sq = (bd**2).reshape(*bd.shape[:lead], -1).sum(-1)
            square_sum = square_sum + (bias_sq[:, None] if lead == 1 else bias_sq)

        # For SZO1, the effective number of parameters is C_out.
        n_params = self.weight.shape[0]
        return square_sum, n_params
