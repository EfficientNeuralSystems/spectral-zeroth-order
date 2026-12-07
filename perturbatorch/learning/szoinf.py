# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""SZO-inf (learning=SZOINF): the kappa -> infinity limit of SZO-kappa, a rank-one weight perturbation
along a representative input (per batch, or per example in batch_mode)."""

import numpy
import torch
import torch.nn.functional as F
from .clipping import apply_grad_clip
from .wp import WPLinear, WPConv2d

EPSILON = 1e-10  # numerical floor of the a* normalisations
#: learning.input_selection: the representative input a* of a shared probe (and, on conv layers with
#: batch_mode=true, of each element's patches).
INPUT_SELECTIONS = ("energy_weighted_mean", "leading_eigenvector")
#: Conv layers compute the energy-weighted patch statistics by convolution (no unfold) once the
#: unfolded patches would exceed this size; below it the unfold is faster.
CONV_PATCH_STATS_MIN_BYTES = 128 * 2**20


def _sample_channel_noise(ref, sampler, weight):
    """Output-channel noise for the rank-one probes, keyed by the layer weight."""
    return sampler.sample(ref, ref.device, key=weight)


def select_representative_input(inputs, method="energy_weighted_mean"):
    """Select a single representative input vector a*.

    Args:
        inputs: (N, d) batch of input vectors.
        method: "energy_weighted_mean" or "leading_eigenvector".

    Returns:
        a_star: (d,) representative input vector.
    """
    N, _ = inputs.shape

    if method == "energy_weighted_mean":
        energies = (inputs**2).sum(dim=1, keepdim=True)  # (N, 1)
        weighted = (inputs * energies).sum(dim=0)  # (d,)
        total = energies.sum(dim=0)  # (1,)
        return weighted / (total + EPSILON)

    elif method == "leading_eigenvector":
        C = (inputs.T @ inputs) / N  # (d, d)
        _, eigvecs = torch.linalg.eigh(C)  # eigenvalues ascending
        v = eigvecs[:, -1]  # leading eigenvector
        # Scale by the root of the leading eigenvalue so magnitude reflects variance
        lam = (inputs @ v).pow(2).mean()
        return v * lam.sqrt()

    raise ValueError(f"Unknown method: {method}")


def select_representative_patch(patches, method="energy_weighted_mean"):
    """Select representative patch a*.

    Args:
        patches: (N, d, L) where d = C_in*kH*kW, L = H_out*W_out
        method: "energy_weighted_mean" (per sample) or "leading_eigenvector"
            (pools all samples into one shared direction).

    Returns:
        a_star: (N, d) one representative patch per batch element.
    """
    N, d, L = patches.shape

    if method == "energy_weighted_mean":
        # einsum avoids materialising a second (N, d, L) copy of patches
        energies = (patches**2).sum(dim=1)  # (N, L)
        total = energies.sum(dim=1, keepdim=True)  # (N, 1)
        weighted = torch.einsum("ndl,nl->nd", patches, energies)  # (N, d)
        return weighted / (total + EPSILON)

    elif method == "leading_eigenvector":
        # Flatten all patches into (N*L, d) and compute covariance
        all_patches = patches.permute(0, 2, 1).reshape(-1, d)  # (N*L, d)
        M = N * L
        C = (all_patches.T @ all_patches) / M  # (d, d)
        _, eigvecs = torch.linalg.eigh(C)  # eigenvalues ascending
        v = eigvecs[:, -1]  # leading eigenvector
        lam = (all_patches @ v).pow(2).mean()
        return (v * lam.sqrt()).unsqueeze(0).expand(N, -1)

    raise ValueError(f"Unknown method: {method}")


def _normalize_to_n_norm(a_star):
    """Scale a_star to unit L2 norm (up to the numerical floor).

    Works for both 1D (d,) and 2D (B, d) — normalisation is over the last dim.
    """
    if a_star.dim() == 1:
        return a_star * numpy.sqrt(1 / ((a_star**2).sum().item() + EPSILON))
    sq = (a_star**2).sum(dim=-1, keepdim=True)  # (B, 1)
    return a_star * torch.sqrt(1 / (sq + EPSILON))


def _energy_weighted_patch_conv(layer, clean, per_sample):
    """``energy_weighted_mean`` of the (bias-augmented) patches, from convolutions instead of an unfold.

    With e_l = |p_l|^2 (bias one included), the weighted sum sum_l e_l p_l is the weight gradient of the
    layer's conv for output gradient e, and e itself is a box filter over sum_c x^2. Same result as
    select_representative_patch / select_representative_input on the unfolded patches.
    """
    conv = dict(stride=layer.stride, padding=layer.padding, dilation=layer.dilation)
    B, C = clean.shape[:2]
    kernel = layer.weight.shape[2:]
    energy = F.conv2d(clean.pow(2).sum(1, keepdim=True), clean.new_ones(1, 1, *kernel), **conv)  # (B, 1, H', W')
    if layer.bias is not None:
        energy = energy + 1
    if per_sample:
        weighted = torch.nn.grad.conv2d_weight(clean.reshape(1, B * C, *clean.shape[2:]), (B, C, *kernel),
                                               energy.reshape(1, B, *energy.shape[2:]), groups=B, **conv)
        weighted, total = weighted.flatten(1), energy.flatten(1).sum(1, keepdim=True)  # (B, d), (B, 1)
    else:
        weighted = torch.nn.grad.conv2d_weight(clean, (1, C, *kernel), energy, **conv).flatten()  # (d,)
        total = energy.sum().reshape(1)
    if layer.bias is not None:
        weighted = torch.cat([weighted, total], dim=-1)
    return weighted / (total + EPSILON)


def _patch_products_conv(layer, clean, a_star):
    """<a*, patch> at every output position of the clean input, (B, L), as a one-channel convolution."""
    conv = dict(stride=layer.stride, padding=layer.padding, dilation=layer.dilation)
    B, C = clean.shape[:2]
    kernel = layer.weight.shape[2:]
    if a_star.dim() == 2:  # one kernel per batch element, folded into groups
        out = F.conv2d(clean.reshape(1, B * C, *clean.shape[2:]), a_star.reshape(B, C, *kernel), groups=B, **conv)
    else:
        out = F.conv2d(clean, a_star.reshape(1, C, *kernel), **conv)
    return out.reshape(B, -1)


class SZOInfLinearFunc(torch.autograd.Function):
    """SZO-inf linear layer: rank-one weight perturbation phi a*^T, applied as phi <a*, x>."""

    @staticmethod
    def forward(
        ctx, input, weights, biases, dist_sampler, input_selection, batch_mode=False,
    ):

        num_samples = dist_sampler.num_samples

        # Matrix multiplying both the clean and noisy forward signals
        output = torch.mm(input, weights.t())
        if biases is not None:
            output += biases

        batch_width = len(input) // (num_samples + 1)
        clean_input = input[:batch_width]  # (B, k_in)

        # Treat bias as an additional '1' in the representative input a*
        if biases is not None:
            aug_clean_input = torch.cat(
                [clean_input, torch.ones(batch_width, 1, device=clean_input.device)],
                dim=1,
            )
        else:
            aug_clean_input = clean_input

        if batch_mode:
            # Per-sample a*: each row of clean_input is its own representative
            # vector, scaled to ‖a*‖² = 1 (across k_in [+ 1] dims).
            a_star_aug = _normalize_to_n_norm(aug_clean_input)  # (B, k_in [+ 1])

            # Output-channel noise per (probe, example): pass an (B, k_out)
            # tensor so dist_sampler returns shape (num_samples, B, k_out).
            noise = _sample_channel_noise(output[:batch_width], dist_sampler, weights)  # (num_samples, B, k_out)

            if biases is not None:
                a_star = a_star_aug[:, :-1]
                bias_term = a_star_aug[:, -1]
            else:
                a_star = a_star_aug
                bias_term = None

            # <a*, x> on the clean input, the same for every probe
            inner_products = torch.einsum("bi,bi->b", clean_input, a_star)[None].repeat(num_samples, 1)
            if biases is not None:
                inner_products += bias_term[None, :]

            output_diff = noise * inner_products[:, :, None]

        else:
            # Single global representative input a*, normalized to ‖a*‖² = 1.
            a_star_aug = select_representative_input(aug_clean_input, input_selection)
            a_star_aug = _normalize_to_n_norm(a_star_aug)

            noise = _sample_channel_noise(weights[:, 0], dist_sampler, weights)

            if biases is not None:
                a_star = a_star_aug[:-1]
                bias_term = a_star_aug[-1]
            else:
                a_star = a_star_aug
                bias_term = None

            inner_products = (clean_input @ a_star)[None].repeat(num_samples, 1)
            if biases is not None:
                inner_products += bias_term

            output_diff = noise[:, None, :] * inner_products[:, :, None]

        output[batch_width:] += output_diff.reshape(
            num_samples * batch_width, *output.shape[1:]
        )

        return output, noise, a_star_aug, output_diff

    @staticmethod
    def backward(ctx, grad_output, grad_noise, grad_a_star_aug, grad_output_diff):
        # forward inputs: input, weights, biases, dist_sampler, input_selection, batch_mode
        return None, None, None, None, None, None


class SZOInfLinear(WPLinear):
    """SZO-inf linear layer.

    Constructs a rank-1 weight perturbation ΔW = φ (a*)ᵀ from a
    representative input a* and channel noise φ, then applies it as a
    weight perturbation. In ``batch_mode`` each batch element gets its own
    a* (the row itself) and its own noise, producing one independent rank-1
    perturbation per (sample, batch) pair.
    """

    def __init__(
        self,
        *args,
        input_selection="energy_weighted_mean",
        batch_mode=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.input_selection = input_selection
        self.batch_mode = batch_mode

    @torch.no_grad()
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.training and self.active:
            output, noise, a_star_aug, output_diff = SZOInfLinearFunc.apply(
                input,
                self.weight,
                self.bias,
                self.dist_sampler,
                self.input_selection,
                self.batch_mode,
            )

            self._noise = noise
            self._a_star_aug = a_star_aug
            self.output_diff = None
            self.clean_input = input[
                : (output.shape[0] // (self.dist_sampler.num_samples + 1))
            ]
            # Awareness readout weights arrive after the forward (receive_awareness); linear: no positions
            self.readout_weights, self._readout_positions = None, None
        else:
            output = F.linear(input, self.weight, self.bias)

        return output

    @property
    def weight_diff(self):
        if not hasattr(self, "_noise") or self._noise is None:
            return None
        a = self._a_star_aug[..., :-1] if self.bias is not None else self._a_star_aug
        if self.batch_mode:
            return torch.einsum("nbo,bi->nboi", self._noise, a)
        return torch.einsum("no,i->noi", self._noise, a)

    @weight_diff.setter
    def weight_diff(self, value):
        # Base class sets this in __init__ or forward; SZOINF uses property instead.
        pass

    @property
    def bias_diff(self):
        if not hasattr(self, "_noise") or self._noise is None or self.bias is None:
            return None
        if self.batch_mode:
            return self._noise * self._a_star_aug[:, -1:]
        return self._noise * self._a_star_aug[-1:]

    @bias_diff.setter
    def bias_diff(self, value):
        pass

    def get_normalization_values(self):
        assert hasattr(self, "_noise"), "forward has not been called"
        # Since a_star_aug is unit-norm, |noise \otimes a_star_aug|^2 = |noise|^2
        square_sum = (self._noise**2).sum(dim=-1)  # (S, B) or (S,)
        if not self.batch_mode:
            square_sum = square_sum[:, None]  # (S, 1)

        # For SZOINF, we have one noise source per output channel (rank-1).
        # Since a_star is unit-norm, the effective number of parameters is k_out.
        n_params = self.weight.shape[0]
        return square_sum, n_params

    @torch.no_grad()
    def update_grads(self, scaling_factor) -> None:
        if not self.active:
            return

        sq_sum, num = self.get_normalization_values()

        scaling_factor = scaling_factor * (num / sq_sum)  # (S, B) or (S, 1)
        # Effective noise per batch element: mean over probes
        # effective_noise: (B, k_out) or (k_out,)
        if self.batch_mode:
            weighted = self._noise if self.readout_weights is None else \
                self._noise * self.readout_weights  # per (example, channel), (1 or S, B, C)
            eff_noise = (scaling_factor[:, :, None] * weighted).mean(
                dim=0
            )  # (B, k_out)
            grad_aug = (
                eff_noise.T @ self._a_star_aug / eff_noise.shape[0]
            )  # (k_out, k_in + 1)
        else:
            credit = scaling_factor.mean(axis=1)[:, None]  # (S, 1)
            if self.readout_weights is not None:
                # Weight each example's differential per channel before the batch mean
                credit = (scaling_factor[:, :, None] * self.readout_weights).mean(axis=1)  # (S, C)
            eff_noise = (credit * self._noise).mean(
                dim=0
            )  # (k_out,)
            grad_aug = torch.outer(eff_noise, self._a_star_aug)  # (k_out, k_in + 1)


        if self.bias is not None:
            self.bias.grad = grad_aug[:, -1]
            self.weight.grad = grad_aug[:, :-1]
        else:
            self.weight.grad = grad_aug[:, :].reshape_as(self.weight)

        apply_grad_clip(self.weight, self.grad_clip)
        if self.bias is not None:
            apply_grad_clip(self.bias, self.grad_clip)


class SZOInfConv2d(WPConv2d):
    """SZO-inf conv layer.

    Constructs a rank-1 kernel perturbation ΔK = φ (a*)ᵀ from a
    representative patch a* and channel noise φ. In ``batch_mode`` each
    batch element gets its own representative patch and its own noise,
    producing one independent rank-1 kernel perturbation per (sample, batch).
    """

    def __init__(
        self,
        *args,
        input_selection="energy_weighted_mean",
        batch_mode=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.input_selection = input_selection
        self.batch_mode = batch_mode

    @torch.no_grad()
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.training and self.active:
            num_samples = self.dist_sampler.num_samples
            batch_width = len(input) // (num_samples + 1)

            clean_input = input[:batch_width]
            conv_kw = dict(stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)
            clean_output = F.conv2d(clean_input, self.weight, self.bias, **conv_kw)
            noisy_rows = input[batch_width:].reshape(num_samples, *clean_input.shape)
            output = clean_output.new_empty(num_samples + 1, *clean_output.shape)
            output[0] = clean_output
            if getattr(self, "noisy_rows_are_clean", False) or torch.equal(noisy_rows, clean_input.expand_as(noisy_rows)):
                output[1:] = clean_output  # only this layer perturbs: the noisy rows' conv is the clean one
            else:
                output[1:] = F.conv2d(input[batch_width:], self.weight, self.bias,
                                      **conv_kw).view(num_samples, *clean_output.shape)
            output = output.view(-1, *clean_output.shape[1:])

            dH, dW = self.dilation
            pH, pW = self.padding
            sH, sW = self.stride
            kH, kW = self.weight.shape[2:4]
            d = self.weight.shape[1] * kH * kW  # C_in * kH * kW
            H_out, W_out = output.shape[2], output.shape[3]

            # energy_weighted_mean (the default) needs only patch energies and energy-weighted patch sums, which
            # convolutions of the clean input give without unfolding (_energy_weighted_patch_conv). That saves
            # memory where the unfolded patches are large; on small layers the unfold is faster.
            patch_bytes = batch_width * (d + 1) * H_out * W_out * clean_input.element_size()
            by_conv = (self.input_selection == "energy_weighted_mean" and self.groups == 1
                       and not isinstance(self.padding, str) and patch_bytes > CONV_PATCH_STATS_MIN_BYTES)
            patches = aug_patches = None
            if not by_conv:
                patches = F.unfold(
                    clean_input,
                    kernel_size=(kH, kW),
                    dilation=(dH, dW),
                    padding=(pH, pW),
                    stride=(sH, sW),
                )  # (B, d, L)

                # Treat bias as an additional '1' in the representative patch a*
                if self.bias is not None:
                    aug_patches = torch.cat(
                        [
                            patches,
                            torch.ones(
                                batch_width, 1, patches.shape[-1], device=patches.device
                            ),
                        ],
                        dim=1,
                    )
                else:
                    aug_patches = patches

            if self.batch_mode:
                # Per-sample representative patch a* (B, d [+ 1]), normalized so
                # ‖a_b*‖² = 1 for each batch element b.
                a_star_aug = (_energy_weighted_patch_conv(self, clean_input, per_sample=True) if by_conv else
                              select_representative_patch(aug_patches, self.input_selection))  # (B, d [+ 1])
                a_star_aug = _normalize_to_n_norm(a_star_aug)

                # Channel noise per (probe, example): pass an (B, C_out) shape
                # so the sampler returns (num_samples, B, C_out).
                channel_ref = output[:batch_width, :, 0, 0]  # (B, C_out)
                noise = _sample_channel_noise(channel_ref, self.dist_sampler, self.weight)  # (num_samples, B, C_out)

                if self.bias is not None:
                    a_star = a_star_aug[:, :-1]
                    bias_term = a_star_aug[:, -1:]
                else:
                    a_star = a_star_aug
                    bias_term = None

                # Spatial output perturbation: a_b*^T x_{b,p,q}, per batch element
                inner_products = (_patch_products_conv(self, clean_input, a_star) if by_conv else
                                  torch.einsum("bd,bdl->bl", a_star, patches))  # (B, L)
                if self.bias is not None:
                    # Add bias contribution to every spatial location
                    inner_products = inner_products + bias_term

                inner_products = inner_products.reshape(
                    1, batch_width, 1, H_out, W_out
                )  # (1, B, 1, H_out, W_out) — channel-broadcast

                output_diff = (
                    noise[:, :, :, None, None]  # (samples, B, C_out, 1, 1)
                    * inner_products  # (samples or 1, B, 1, H, W)
                )  # (samples, B, C_out, H, W)

            else:
                # Single global representative patch a* across all batch elements
                # and spatial positions, normalized to ‖a*‖² = 1.
                if by_conv:
                    a_star_aug = _energy_weighted_patch_conv(self, clean_input, per_sample=False)  # (d [+ 1],)
                else:
                    all_aug_patches = aug_patches.permute(0, 2, 1).reshape(
                        -1, aug_patches.shape[1]
                    )  # (B*L, d [+ 1])
                    a_star_aug = select_representative_input(
                        all_aug_patches, self.input_selection
                    )  # (d [+ 1],)
                a_star_aug = _normalize_to_n_norm(a_star_aug)

                # Channel noise shared across batch
                channel_ref = self.weight[:, 0, 0, 0]  # (C_out,)
                noise = _sample_channel_noise(channel_ref, self.dist_sampler, self.weight)  # (num_samples, C_out)

                if self.bias is not None:
                    a_star = a_star_aug[:-1]
                    bias_term = a_star_aug[-1:]
                else:
                    a_star = a_star_aug
                    bias_term = None

                inner_products = (_patch_products_conv(self, clean_input, a_star) if by_conv else
                                  torch.einsum("d,bdl->bl", a_star, patches))  # (B, L)
                if self.bias is not None:
                    inner_products = inner_products + bias_term

                inner_products = inner_products.reshape(
                    1, batch_width, 1, H_out, W_out
                )  # (1, B, 1, H_out, W_out)

                output_diff = (
                    noise[:, None, :, None, None]  # (samples, 1, C_out, 1, 1)
                    * inner_products  # (samples or 1, B, 1, H, W)
                )  # (samples, B, C_out, H_out, W_out)

            # Awareness: s^2 averaged over positions, weighted by (a*^T x_l)^2 (receive_awareness)
            self.readout_weights = None
            self._readout_positions = inner_products.flatten(3).pow(2) if self.act_readout else None  # (samples or 1, B, 1, L)
            output[batch_width:] += output_diff.reshape(-1, *output.shape[1:])

            self._noise = noise
            self._a_star_aug = a_star_aug
            self.output_diff = None
            self.clean_input = input[
                : (output.shape[0] // (self.dist_sampler.num_samples + 1))
            ]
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

    @property
    def weight_diff(self):
        if not hasattr(self, "_noise") or self._noise is None:
            return None
        a = self._a_star_aug[..., :-1] if self.bias is not None else self._a_star_aug
        if self.batch_mode:
            # noise: (S, B, O), a_star_aug: (B, I+1)
            wd = torch.einsum("nbo,bi->nboi", self._noise, a)
            return wd.reshape(
                self._noise.shape[0], self._noise.shape[1], *self.weight.shape
            )
        wd = torch.einsum("no,i->noi", self._noise, a)
        return wd.reshape(self._noise.shape[0], *self.weight.shape)

    @weight_diff.setter
    def weight_diff(self, value):
        pass

    @property
    def bias_diff(self):
        if not hasattr(self, "_noise") or self._noise is None or self.bias is None:
            return None
        if self.batch_mode:
            return self._noise * self._a_star_aug[:, -1:]
        return self._noise * self._a_star_aug[-1:]

    @bias_diff.setter
    def bias_diff(self, value):
        pass

    def get_normalization_values(self):
        assert hasattr(self, "_noise"), "forward has not been called"
        # |noise \otimes a_star_aug|^2 = |noise|^2
        square_sum = (self._noise**2).sum(dim=-1)  # (S, B) or (S,)
        if not self.batch_mode:
            square_sum = square_sum[:, None]  # (S, 1)

        # For SZOINF, we have one noise source per output channel (rank-1).
        n_params = self.weight.shape[0]
        return square_sum, n_params

    @torch.no_grad()
    def update_grads(self, scaling_factor) -> None:
        if not self.active:
            return

        sq_sum, num = self.get_normalization_values()

        scaling_factor = scaling_factor * (num / sq_sum)  # (S, B) or (S, 1)
        if self.batch_mode:
            weighted = self._noise if self.readout_weights is None else \
                self._noise * self.readout_weights  # per (example, channel), (1 or S, B, C)
            eff_noise = (scaling_factor[:, :, None] * weighted).mean(
                dim=0
            )  # (B, C_out)
            grad_aug = (
                eff_noise.T @ self._a_star_aug / eff_noise.shape[0]
            )  # (C_out, d + 1)
        else:
            credit = scaling_factor.mean(axis=1)[:, None]  # (S, 1)
            if self.readout_weights is not None:
                # Weight each example's differential per channel before the batch mean
                credit = (scaling_factor[:, :, None] * self.readout_weights).mean(axis=1)  # (S, C)
            eff_noise = (credit * self._noise).mean(
                dim=0
            )  # (C_out,)
            grad_aug = torch.outer(eff_noise, self._a_star_aug)  # (C_out, d + 1)

        if self.bias is not None:
            self.weight.grad = grad_aug[:, :-1].reshape_as(self.weight)
            self.bias.grad = grad_aug[:, -1].reshape_as(self.bias)
        else:
            self.weight.grad = grad_aug[:, :].reshape_as(self.weight)

        apply_grad_clip(self.weight, self.grad_clip)
        if self.bias is not None:
            apply_grad_clip(self.bias, self.grad_clip)
