# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Node perturbation (NP): Gaussian noise on a layer's outputs; the loss difference credits that noise."""

import torch
import torch.nn.functional as F
import numpy as np
from .base import PerturbedLayerMixin
from .clipping import apply_grad_clip


def _sample_node_noise(reference, sampler, weight):
    return sampler.sample(reference, reference.device, key=weight)


def _node_output_diff(layer):
    """Node credit direction: the node signal ``output_diff``, weighted per unit by the awareness weight ``s**2``.

    The node signal is NP's injected node noise or NTWP's measured output change. The
    normaliser stays the unweighted energy (``get_normalization_values``), so for a
    0/1 slope the expected node credit is the node gradient itself.
    """
    noise = layer.output_diff
    return noise if layer.awareness is None else noise * layer.awareness


def _measured_difference(output, num_samples):
    """Noisy minus clean rows of a layer output, shaped (num_samples, batch, ...).

    NTWP's node signal: the measured change of the layer output, as in activity-based node
    perturbation (Dalm, van Gerven & Ahmad, "Node perturbation can effectively train multi-layer
    neural networks", eq. 6), not the perturbation the layer injected itself (NP's node signal).
    Under a simultaneous schedule it also carries the noise arriving from upstream layers; under
    the sequential (iterative) schedule only this layer is perturbed and the two coincide up to rounding.
    """
    batch_width = output.shape[0] // (num_samples + 1)
    return output[batch_width:].reshape(num_samples, batch_width, *output.shape[1:]) - output[:batch_width].unsqueeze(0)


class NPLinearFunc(torch.autograd.Function):
    """Linear layer with noise injection at nodes"""

    @staticmethod
    def forward(ctx, input, weights, biases, dist_sampler, batch_mode=True):

        num_samples = dist_sampler.num_samples

        # Matrix multiplying both the clean and noisy forward signals
        output = torch.mm(input, weights.t())
        batch_width = len(input) // (num_samples + 1)

        if batch_mode:
            noise = _sample_node_noise(
                output[:batch_width], dist_sampler, weights
            )  # (num_samples, batch_width, k_out)
        else:
            # One noise vector per probe, shared across the batch.
            # Materialised to (num_samples, batch_width, k_out) so the
            # rest of the pipeline (output_diff bookkeeping, update_grads) can
            # treat it identically to the per-element (batch_mode) case.
            noise = _sample_node_noise(
                output[:1], dist_sampler, weights
            )  # (num_samples, 1, k_out)
            noise = noise.expand(
                num_samples, batch_width, *output.shape[1:]
            ).contiguous()

        output[batch_width:] += noise.reshape(-1, *output.shape[1:])
        if biases is not None:
            output += biases

        # compute the output
        return output, noise

    @staticmethod
    def backward(ctx, grad_output, grad_noise):
        # forward inputs: input, weights, biases, dist_sampler, batch_mode
        return None, None, None, None, None


class NPLinear(PerturbedLayerMixin, torch.nn.Linear):
    """Node Perturbation (NP) layer with saved noise.

    ``batch_mode``: independent node noise per batch element (default) or one draw shared by the batch.
    """

    def __init__(self, dist_sampler, *args, batch_mode=True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._init_perturbed_state()
        self.dist_sampler = dist_sampler
        self.batch_mode = batch_mode

    def __str__(self):
        return f"{self.__class__.__name__}(in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None})"

    @torch.no_grad()
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.training and self.active:

            num_samples = int(self.dist_sampler.num_samples)
            batch_width = int(input.shape[0]) // (num_samples + 1)

            # The clean rows and the K noisy row blocks go through the layer in one pass
            output, noise = NPLinearFunc.apply(
                input,
                self.weight,
                self.bias,
                self.dist_sampler,
                self.batch_mode,
            )

            self.clean_input = input[:batch_width]
            self.output_diff = noise  # [samples, batch, out_features]

        else:
            output = F.linear(input, self.weight, self.bias)
        return output

    @torch.no_grad()
    def update_grads(self, scaling_factor) -> None:
        if not self.active:
            return

        noise = _node_output_diff(self)

        sq_sum, num = self.get_normalization_values()

        # Floor against 0/0: a (sample, batch) slot can have ~zero noise
        # energy while its loss differential is also zero. Unfloored,
        # 0 * (num/0) = NaN and poisons the weights. The floor only binds
        # in that regime.
        ratio = num / sq_sum.clamp_min(float(num) * 1e-12)

        scaling_factor = scaling_factor * ratio
        # Rescale grad data - to be used at end of gradient pass
        scaled_out_diff = scaling_factor[:, :, None] * noise

        scaled_out_diff = scaled_out_diff / (
            self.dist_sampler.num_samples * self.output_diff.shape[1]
        )

        # sum over probes first, then BLAS mm: faster than the 3-index einsum
        node_credit = scaled_out_diff.sum(0)
        self.weight.grad = node_credit.to(self.weight.dtype).T @ self.clean_input.to(self.weight.dtype)

        if self.bias is not None:
            self.bias.grad = scaled_out_diff.sum((0, 1)).to(self.bias.dtype)

        # grad clip
        apply_grad_clip(self.weight, self.grad_clip)
        if self.bias is not None:
            apply_grad_clip(self.bias, self.grad_clip)

    def get_normalization_values(self):
        assert self.output_diff is not None, "output_diff has not been computed"
        square_sum = torch.sum(self.output_diff**2, axis=-1)  # unweighted energy (see _node_output_diff)
        n_params = np.prod(self.output_diff.shape[2:])
        return square_sum, n_params


class NPConvFunc(torch.autograd.Function):
    """Conv layer with noise injection at nodes"""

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
        batch_mode=True,
    ):

        num_samples = dist_sampler.num_samples
        batch_width = int(input.shape[0]) // int(num_samples + 1)

        # Matrix multiplying both the clean and noisy forward signals
        output = torch.nn.functional.conv2d(
            input,
            weights,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=biases,
        )

        if batch_mode:
            noise = _sample_node_noise(
                output[:batch_width], dist_sampler, weights
            )  # (num_samples, batch_width, C_out, H_out, W_out)
        else:
            # One noise map per probe, shared across the batch.
            noise = _sample_node_noise(
                output[:1], dist_sampler, weights
            )  # (num_samples, 1, C_out, H_out, W_out)
            noise = noise.expand(
                num_samples, batch_width, *output.shape[1:]
            ).contiguous()

        output[batch_width:] += noise.reshape(-1, *output.shape[1:])
        # compute the output
        return output, noise

    @staticmethod
    def backward(ctx, grad_output, grad_noise):
        # forward inputs: input, weights, biases, stride, padding, dilation, groups, dist_sampler, batch_mode
        return None, None, None, None, None, None, None, None, None


class NPConv2d(PerturbedLayerMixin, torch.nn.Conv2d):
    """Node Perturbation (NP) conv layer: node noise on every output unit (channel x position); ``batch_mode`` as NPLinear."""

    def __init__(self, *args, dist_sampler, batch_mode=True, **kwargs) -> None:
        super(NPConv2d, self).__init__(*args, **kwargs)
        self._init_perturbed_state()
        self.dist_sampler = dist_sampler
        self.batch_mode = batch_mode

    def __str__(self):
        return f"{self.__class__.__name__}({self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}, bias={self.bias is not None})"

    @torch.no_grad()
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.training and self.active:
            # The clean rows and the K noisy row blocks go through the layer in one pass
            output, noise = NPConvFunc.apply(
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

            num_samples = self.dist_sampler.num_samples
            batch_width = int(input.shape[0]) // int(num_samples + 1)

            self.clean_input = input[:batch_width]
            self.output_diff = noise  # [samples, batch, out_channels, out_h, out_w]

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

    @torch.no_grad()
    def update_grads(self, scaling_factor) -> None:
        if not self.active:
            return

        noise = _node_output_diff(self)

        sq_sum, num = self.get_normalization_values()

        # 0/0 floor: see NPLinear (a slot with ~zero noise energy would
        # otherwise NaN the weights).
        ratio = num / sq_sum.clamp_min(float(num) * 1e-12)
        scaling_factor = scaling_factor * ratio

        # Loss differential x node signal per (probe, example), averaged over both
        out_grad = scaling_factor[:, :, None, None, None] * noise

        out_grad = out_grad / (
            self.output_diff.shape[0] * self.output_diff.shape[1]
        )

        # Sum over probes, then map the node credit to the kernel through the clean input
        out_grad = out_grad.sum(axis=0)

        self.weight.grad = torch.nn.grad.conv2d_weight(
            self.clean_input.to(self.weight.dtype),
            self.weight.shape,
            out_grad.to(self.weight.dtype),
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )

        if self.bias is not None:
            self.bias.grad = out_grad.sum((0, 2, 3)).to(self.bias.dtype)

        # grad clip
        apply_grad_clip(self.weight, self.grad_clip)
        if self.bias is not None:
            apply_grad_clip(self.bias, self.grad_clip)

    def get_normalization_values(self):
        assert self.output_diff is not None, "output_diff has not been computed"
        square_sum = (self.output_diff**2).sum(-1).sum(-1).sum(-1)  # unweighted energy (see _node_output_diff)
        return square_sum, np.prod(self.output_diff.shape[2:])


