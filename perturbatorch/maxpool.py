# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""A conv layer followed by 2x2 max-pooling, one stage of the CIFAR-10 CNN. It keeps the pooling mask for
activation awareness."""

import torch


class MaxPoolConvLayer(torch.nn.Module):
    def __init__(
        self,
        layer: torch.nn.Module,
        maxpool: torch.nn.Module | None = None,
    ):
        super(MaxPoolConvLayer, self).__init__()
        self.layer = layer
        self.maxpool = maxpool
        self.max_unpool = torch.nn.MaxUnpool2d(kernel_size=2, stride=2)
        self.estimate_act_fn_grad = False  # set by convert_model when the wrapper hands over the awareness weight
        self._conv_output = self._pool_output = self._pool_indices = None

    def forward(self, x):
        conv_output = self.layer(x)

        if self.maxpool is not None:
            if self.training:
                maxpool_output, maxpool_indices = self.maxpool(conv_output)
                if self.estimate_act_fn_grad and getattr(self.layer, "active", True):  # for this forward's hand-off (pooled_slope)
                    self._conv_output, self._pool_output, self._pool_indices = conv_output, maxpool_output, maxpool_indices
            else:
                maxpool_output, _ = self.maxpool(conv_output)

        return maxpool_output

    def pooled_slope(self, activation):
        """Slope of ``activation(maxpool(conv output))`` at each conv output unit, ``(K, B, C, H, W)``.

        The activation's derivative at the clean pooled output, routed back through each
        noisy row's own pool indices: zero at the units a probe did not pass through, so
        the max-pool mask is part of the slope. Where a probe changes a window's winner
        (ties, near-ties) the unit it actually passed through gets the credit; the clean
        argmax would credit another unit, whose expected credit in an m-way tie is 1/m.
        """
        from .activation import local_slope  # local import: activation imports this module

        num_samples = self.layer.dist_sampler.num_samples
        conv_out, pool_out, indices = self._conv_output, self._pool_output, self._pool_indices
        self._conv_output = self._pool_output = self._pool_indices = None
        bw = len(conv_out) // (num_samples + 1)
        s_pool = local_slope(activation, pool_out[:bw])  # (B, C, h, w)
        s_pool = s_pool.expand(num_samples, *s_pool.shape).reshape(-1, *s_pool.shape[1:])
        scattered = self.max_unpool(s_pool, indices[bw:], output_size=conv_out.shape[-2:])
        return scattered.reshape(num_samples, bw, *conv_out.shape[1:])

    def __repr__(self):
        return f"MaxPoolConvLayer(layer={self.layer}, maxpool={self.maxpool})"

    def __str__(self):
        return self.__repr__()
