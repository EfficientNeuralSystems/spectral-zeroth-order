# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Node through weight perturbation (NTWP): WP's forward (noise on the weights) with NP's node-space
update."""

import torch
from . import wp
from . import np


class NTWPLinear(np.NPLinear):
    """Node-Through-Weight Perturbation (NTWP) layer.

    WP's forward (one weight perturbation shared by the batch) with NP's node-space update,
    whose node signal is the measured change of the layer output. Per-sample credit
    (``learning.credit: native``) makes it NP in expectation; per-batch credit
    (``batch_scalar``) gives SZO-1's geometry ``G C`` (up to scale when the inputs have equal norms).
    """

    def __init__(self, *args, batch_mode: bool = False, **kwargs) -> None:
        # No per-element mode: batch_mode is accepted and ignored. The noise is one
        # weight perturbation shared by the batch (NP's default, True, must not leak in).
        super().__init__(*args, batch_mode=False, **kwargs)

    @torch.no_grad()
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        output = wp.WPLinear.forward(self, input)
        if self.training and self.active:
            # Node signal: the measured change of the layer output, noisy minus clean rows
            self.output_diff = np._measured_difference(output, self.dist_sampler.num_samples)
        return output

    def get_normalization_values(self):
        # NPLinear already returns k_out; stated explicitly to match NTWPConv2d.
        square_sum, _ = np.NPLinear.get_normalization_values(self)
        return square_sum, self.weight.shape[0]


##########
# Convolutional NTWP Layer
##########


class NTWPConv2d(np.NPConv2d):
    """NTWP conv layer: WPConv2d's forward with NPConv2d's update (see NTWPLinear)."""

    def __init__(self, *args, batch_mode: bool = False, **kwargs) -> None:
        # No per-element mode: batch_mode is accepted and ignored. The noise is one
        # weight perturbation shared by the batch (NP's default, True, must not leak in).
        super().__init__(*args, batch_mode=False, **kwargs)

    @torch.no_grad()
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        output = wp.WPConv2d.forward(self, input)
        if self.training and self.active:
            # Node signal: the measured change of the layer output, noisy minus clean rows
            self.output_diff = np._measured_difference(output, self.dist_sampler.num_samples)
        return output

    def get_normalization_values(self):
        # NPConv2d's energy, but n_params = C_out (not C_out x H x W), the same
        # count SZO1 and SZOINF normalise by.
        square_sum, _ = np.NPConv2d.get_normalization_values(self)
        return square_sum, self.weight.shape[0]
