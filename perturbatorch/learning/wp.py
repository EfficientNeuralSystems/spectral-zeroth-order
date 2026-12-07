# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Weight perturbation (WP): Gaussian noise on a layer's weights and biases; the loss difference credits
that noise. Its forward pass is shared by NTWP, SZO-kappa and SZO-inf."""

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
import numpy as np
from .base import PerturbedLayerMixin
from .clipping import apply_grad_clip

if TYPE_CHECKING:
    from ..dist_samplers import NormalDistSampler


def _channel_credit(layer, scaling_factor):
    """Loss differentials ``(S, B)`` collapsed as the layer's probes require.

    Shared probes give ``(S,)``, per-element probes (``batch_mode``) ``(S, B)``.
    With readout weights (``estimate_act_fn_grad`` on WP / SZO1, learning/output_side.py)
    each example's differential is first weighted per output channel, giving
    ``(S, C_out)`` / ``(S, B, C_out)``.
    """
    per_example = getattr(layer, "batch_mode", False)
    weights = layer.readout_weights
    if weights is None:
        return scaling_factor if per_example else scaling_factor.mean(axis=1)
    credit = scaling_factor[:, :, None] * weights  # weights (B, C_out) or (S, B, C_out)
    return credit if per_example else credit.mean(axis=1)


def _probe_energy(layer):
    """Squared norm of each probe ``(S, 1)``, or ``(S, B)`` in batch_mode (each element's probe has its own
    energy), and the number of perturbed parameters."""
    assert layer.weight_diff is not None, "weight_diff has not been computed"
    lead = 2 if layer.batch_mode else 1
    square_sum = (layer.weight_diff**2).reshape(*layer.weight_diff.shape[:lead], -1).sum(-1)
    if lead == 1:
        square_sum = square_sum[:, None]
    n_params = np.prod(layer.weight.shape)
    if layer.bias is not None:
        square_sum += (layer.bias_diff**2).reshape(*layer.bias_diff.shape[:lead], -1).sum(-1).reshape(square_sum.shape)
        n_params += np.prod(layer.bias.shape)
    return square_sum, n_params


def _expand(credit, diff):
    """Broadcast ``credit`` over the trailing parameter axes of ``diff``."""
    return credit.reshape(*credit.shape, *([1] * (diff.ndim - credit.ndim)))


class WPLinearFunc(torch.autograd.Function):
    """Linear layer with noise injection at weights"""

    @staticmethod
    def forward(ctx, input, weights, biases, dist_sampler, batch_mode=False):

        num_samples = dist_sampler.num_samples

        # Matrix multiplying both the clean and noisy forward signals
        output = torch.mm(input, weights.t())
        batch_width = len(input) // (num_samples + 1)

        # batch_mode draws an independent perturbation per batch element, so
        # each element's loss differential probes a different direction.
        bs = batch_width if batch_mode else None
        weight_diff = dist_sampler.sample(weights, weights.device, batch_size=bs)

        noisy_input = input[batch_width:].reshape(
            num_samples, batch_width, *input.shape[1:]
        )
        output_diff = torch.einsum(
            "nbij, nbj->nbi" if batch_mode else "nij, nbj->nbi",
            weight_diff,
            noisy_input,
        )

        bias_diff = None
        if biases is not None:
            output += biases
            bias_diff = dist_sampler.sample(biases, biases.device, batch_size=bs)
            output_diff += bias_diff if batch_mode else bias_diff.unsqueeze(1)

        output[batch_width:] += output_diff.reshape(
            num_samples * batch_width, *output.shape[1:]
        )

        # compute the output
        return output, weight_diff, bias_diff, output_diff

    @staticmethod
    def backward(ctx, grad_output, grad_weight_diff, grad_bias_diff, grad_output_diff):
        # forward inputs: input, weights, biases, dist_sampler, batch_mode
        return None, None, None, None, None


class WPLinear(PerturbedLayerMixin, torch.nn.Linear):
    """Weight Perturbation (WP) layer with saved noise"""

    def __init__(
        self,
        *args,
        dist_sampler,
        batch_mode: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._init_perturbed_state()
        self.dist_sampler = dist_sampler
        # If True, draw an independent weight perturbation per batch element
        # rather than one shared across the batch (see WPLinearFunc).
        self.batch_mode = batch_mode
        self.weight_diff = None
        self.bias_diff = None

    def __str__(self):
        return f"{self.__class__.__name__}(in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None})"

    @torch.no_grad()
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # The clean rows and the K noisy row blocks go through the layer in one pass
        if self.training and self.active:
            output, weight_diff, bias_diff, output_diff = WPLinearFunc.apply(
                input,
                self.weight,
                self.bias,
                self.dist_sampler,
                self.batch_mode,
            )

            self.weight_diff = weight_diff
            self.bias_diff = bias_diff
            self.output_diff = output_diff
            self.clean_input = input[
                : (output.shape[0] // (self.dist_sampler.num_samples + 1))
            ]
            # Awareness readout weights arrive after the forward (receive_awareness); linear: no positions
            self.readout_weights, self._readout_positions = None, None
        else:
            output = F.linear(input, self.weight, self.bias)
        return output

    @torch.no_grad()
    def update_grads(self, scaling_factor) -> None:
        if not self.active:
            return
        sq_sum, num = self.get_normalization_values()
        sq_sum = sq_sum.clamp_min(float(num) * 1e-12)

        scaling_factor = scaling_factor * (num / sq_sum)
        # Rescale grad data - to be used at end of gradient pass
        credit = _channel_credit(self, scaling_factor)  # (S[, B][, C_out])
        # Each element carries its own probe under batch_mode, so the differential
        # is not collapsed across the batch.
        batch_axes = (0, 1) if self.batch_mode else 0
        self.weight.grad = torch.mean(_expand(credit, self.weight_diff) * self.weight_diff, axis=batch_axes)

        if self.bias is not None:
            scaled_bias_diff = _expand(credit, self.bias_diff) * self.bias_diff
            self.bias.grad = torch.mean(scaled_bias_diff, axis=batch_axes)

        # grad clip
        apply_grad_clip(self.weight, self.grad_clip)
        if self.bias is not None:
            apply_grad_clip(self.bias, self.grad_clip)

    def get_normalization_values(self):
        return _probe_energy(self)


##########
# Convolutional WP Layer
##########


class WPConvFunc(torch.autograd.Function):
    """Conv layer with noise injection at weights"""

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
        batch_mode=False,
    ):
        # Extract number of noisy samples and compute clean batch size
        num_samples = dist_sampler.num_samples
        batch_width = len(input) // (num_samples + 1)

        # Sample noise for weights and biases (shape: [num_samples, ...], or
        # [num_samples, batch, ...] when batch_mode)
        bs = batch_width if batch_mode else None
        weight_diff = dist_sampler.sample(weights, weights.device, batch_size=bs)
        biases_diff = None
        if biases is not None:
            biases_diff = dist_sampler.sample(biases, biases.device, batch_size=bs)

        # Clean convolution on first batch_width samples
        output_1 = F.conv2d(
            input[:batch_width],
            weights,
            bias=biases,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )

        if batch_mode:
            # Per-element kernels: fold (sample, batch) into groups so every
            # pair gets its own kernel in a single call (reshapes are views,
            # no permute overhead). Layer-level groups > 1 unsupported.
            assert groups == 1, "batch_mode conv requires groups=1"
            c_in, c_out = input.shape[1], weights.shape[0]
            n_groups = num_samples * batch_width
            grouped_input = input[batch_width:].reshape(1, n_groups * c_in, *input.shape[2:])
            grouped_weights = (weights.unsqueeze(0).unsqueeze(0) + weight_diff).reshape(
                n_groups * c_out, *weights.shape[1:]
            )
            grouped_biases = (
                (biases.unsqueeze(0).unsqueeze(0) + biases_diff).reshape(-1) if biases is not None else None
            )
            output_2 = F.conv2d(
                grouped_input,
                grouped_weights,
                bias=grouped_biases,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=n_groups,
            ).reshape(num_samples * batch_width, c_out, *output_1.shape[2:])
            return torch.cat([output_1, output_2], dim=0), weight_diff, biases_diff

        # K separate standard convolutions, one per probe, rather than one grouped
        # convolution: no permute+contiguous copy, and cuDNN can use its
        # most-optimised kernels for each call.
        noisy_list = []
        for k in range(num_samples):
            b_k = (biases + biases_diff[k]) if biases is not None else None
            noisy_list.append(
                F.conv2d(
                    input[batch_width * (k + 1) : batch_width * (k + 2)],
                    weights + weight_diff[k],
                    bias=b_k,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                )
            )

        # One cat instead of two: avoids an extra (num_samples*batch_width, ...) allocation.
        output = torch.cat([output_1] + noisy_list, dim=0)

        # output_diff is not computed here; WPConv2d does not use it in update_grads.
        # Subclasses that need it (NTWPConv2d) compute it themselves
        # from the returned output tensor.
        return output, weight_diff, biases_diff

    @staticmethod
    def backward(ctx, grad_output, grad_weight_diff, grad_biases_diff):
        # forward inputs: input, weights, biases, stride, padding, dilation,
        # groups, dist_sampler, batch_mode
        return None, None, None, None, None, None, None, None, None


class WPConv2d(PerturbedLayerMixin, torch.nn.Conv2d):
    """Weight Perturbation (WP) conv layer: one kernel perturbation per probe, shared by the batch, or one per
    batch element in ``batch_mode``."""

    def __init__(
        self,
        *args,
        dist_sampler: "NormalDistSampler | None" = None,
        batch_mode: bool = False,
        **kwargs,
    ) -> None:
        super(WPConv2d, self).__init__(*args, **kwargs)
        self._init_perturbed_state()
        self.dist_sampler = dist_sampler
        # Per-element probes (one per batch element), see WPConvFunc.
        self.batch_mode = batch_mode

    def __str__(self):
        return f"{self.__class__.__name__}({self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}, bias={self.bias is not None})"

    @torch.no_grad()
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.training and self.active:
            # Compute both clean and noisy outputs, store noise diffs for gradient updates.
            # output_diff is NOT returned by WPConvFunc; pure WP does not use it in
            # update_grads. NTWPConv2d computes it from the output tensor.
            output, weight_diff, bias_diff = WPConvFunc.apply(
                input,
                self.weight,
                self.bias,
                self.stride,
                self.padding,
                self.dilation,
                self.groups,
                self.dist_sampler,
                self.batch_mode,
            )

            self.weight_diff = weight_diff
            self.bias_diff = bias_diff
            self.output_diff = None
            self.clean_input = input[
                : (output.shape[0] // (self.dist_sampler.num_samples + 1))
            ]
            # Awareness: s^2 averaged over positions, weighted by each probe's own Delta y^2 (the noisy
            # rows minus the clean ones: Delta W x when only this layer is perturbed, as in a
            # sequential schedule); the weights arrive after the forward (receive_awareness).
            self.readout_weights = None
            self._readout_positions = None
            if self.act_readout:
                k, bw = self.dist_sampler.num_samples, len(self.clean_input)
                delta_y = output[bw:].reshape(k, bw, *output.shape[1:]) - output[:bw].unsqueeze(0)
                self._readout_positions = delta_y.flatten(3).pow(2)

        else:
            # Standard convolution without noise during inference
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

    @torch.no_grad()
    def update_grads(self, scaling_factor) -> None:
        if not self.active:
            return
        # Compute normalization: sum of squared noise per sample, total params
        sq_sum, num = self.get_normalization_values()
        sq_sum = sq_sum.clamp_min(float(num) * 1e-12)

        scaling_factor = scaling_factor * (num / sq_sum)
        # Each element carries its own kernel under batch_mode: no batch
        # collapse. Trailing singleton axes derive from the diffs' ndim so
        # both the 5-D shared and 6-D per-element layouts work.
        credit = _channel_credit(self, scaling_factor)  # (S[, B][, C_out])
        batch_axes = (0, 1) if self.batch_mode else 0
        self.weight.grad, bias_grad = self._probe_mean(credit, batch_axes)

        if self.bias is not None:
            self.bias.grad = bias_grad

        # grad clip
        apply_grad_clip(self.weight, self.grad_clip)
        if self.bias is not None:
            apply_grad_clip(self.bias, self.grad_clip)

    def _probe_mean(self, credit, axes):
        """Credit-weighted mean of the probes over ``axes``: ``(weight_grad, bias_grad)``.

        Overridden by SZO1Conv2d, whose large per-element probes are kept factored.
        """
        weight_grad = (_expand(credit, self.weight_diff) * self.weight_diff).mean(axis=axes)
        if self.bias is None:
            return weight_grad, None
        return weight_grad, (_expand(credit, self.bias_diff) * self.bias_diff).mean(axis=axes)

    def get_normalization_values(self):
        return _probe_energy(self)
