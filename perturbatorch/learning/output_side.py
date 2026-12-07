# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Activation awareness for the weight-space readouts (WP, SZO1, SZOINF).

The slope ``s`` of the nonlinearity after a layer enters through the awareness
weight ``w = s**2`` (activation.awareness_weight: the derivative at the clean
output, routed through each probe's own max-pool winner).

Readout (``learning.noise.estimate_act_fn_grad``, WP / SZO1 / SZOINF): after the
forward the wrapper hands the layer ``w``; each loss differential is weighted per
(example, output channel) before the update is aggregated,
``g_i ~ sum_b dL_b w_bi Delta W_i``, with ``w_bi = sum_l w_bil p_bl / sum_l p_bl``:
``w`` averaged over the positions of a conv, weighted by how much the probe changed
each position's output (``p = (a*^T x_l)^2`` for SZO-inf, ``Delta y^2`` otherwise).
Raw, not renormalised, so ``w = 1`` reproduces the unaware update. On a linear layer a
0/1 slope (ReLU) masks whole units, which keeps the rule's own expected update. On a conv
layer the weight is one number per (example, channel), the slope averaged over positions,
so it scales the channel's update instead of masking positions: behind a 2x2 max-pool
(about 1 position in 4 wins) the step shrinks by about 4x. The weights stay per example even when
the probe is shared by the batch. See :func:`readout_weights`.
"""

import torch


def readout_weights(weight: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
    """Per-(example, channel) readout weights from the awareness weight ``w = s**2``.

    ``sum_l w_l p_l / sum_l p_l`` over a conv's positions, ``p`` = how much the probe
    changed each position's output (``Delta y**2``; ``(a*^T x_l)**2`` for SZO-inf); a
    linear layer has one position. Raw (not renormalised over channels): for a 0/1 slope on
    a linear layer the expected update is the rule's own unaware target; on a conv layer the
    position average scales the channel (see the module docstring).

    Args:
        weight: ``(1 or K, B, C_out)`` or ``(1 or K, B, C_out, H, W)``.
        positions: broadcastable to ``(K, B, C_out, H*W)`` (conv only; ``None`` = uniform).

    Returns:
        ``(1 or K, B, C_out)``.
    """
    w = weight.to(torch.promote_types(weight.dtype, torch.float32))
    tiny = torch.finfo(w.dtype).tiny
    if w.ndim > 3:
        w = w.flatten(3)
        p = torch.ones_like(w[..., :1, :]) if positions is None else positions.to(w)
        w = (w * p).sum(-1) / p.sum(-1).clamp_min(tiny)
    return w
