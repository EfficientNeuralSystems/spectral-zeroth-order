# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Common mixin for all perturbation-based layer classes."""
import torch

#: Per-step tensors a layer keeps from its forward for its update. They scale
#: with num_samples x batch (node eligibilities, per-sample probes, awareness
#: weights); kept on every layer they sum over the network and exhaust GPU memory
#: under a sequential schedule on large networks. Released after update_grads; the
#: next forward rebuilds them.
STEP_STATE = ("output_diff", "weight_diff", "bias_diff", "_noise", "_a_star_aug", "readout_weights",
              "_readout_positions", "awareness", "clean_input",
              "probe_coef", "probe_patches", "probe_gram")


class PerturbedLayerMixin:
    """Mixin providing common perturb-specific state for all converted layers.

    Add as the first parent alongside the PyTorch layer base class, e.g.::

        class NPLinear(PerturbedLayerMixin, nn.Linear): ...

    Then call ``_init_perturbed_state()`` at the start of ``__init__``
    (after ``super().__init__(...)``).

    Initialises the attributes that ``convert_model`` otherwise sets via
    ``setattr`` post-construction, ensuring they always exist from ``__init__``
    onward so direct ``self.attr`` access is safe everywhere (no defensive
    ``getattr`` fallbacks needed in forward / update_grads).
    """

    def _init_perturbed_state(self) -> None:
        """Initialise common perturb-specific state.  Call in __init__."""
        self.active: bool = True
        self.grad_clip: float = 0.0
        # Activation awareness (learning.noise.estimate_act_fn_grad). After each forward the
        # enclosing activation wrapper hands the layer its per-unit weight w = s**2,
        # (1 or K, B, *unit_shape) (activation.awareness_weight; K behind a max-pool, whose
        # mask differs per probe): node-space rules (NP, NTWP) weight their node credit with
        # it (np._node_output_diff); weight-space rules (WP, SZO1, SZOINF; act_readout set by
        # convert_model) reduce it to per-(example, channel) readout_weights
        # (learning/output_side.py), using the position weights their forward stored.
        self.awareness = None
        self.act_readout: bool = False
        self.readout_weights = None
        self._readout_positions = None

    def release_step_state(self) -> None:
        """Drop this step's forward tensors (see ``STEP_STATE``) once the update is computed."""
        for name in STEP_STATE:
            if name in self.__dict__:  # plain attributes only; derived properties are left alone
                self.__dict__[name] = None

    def receive_awareness(self, weight: torch.Tensor) -> None:
        """Awareness weight ``w = s**2`` for this forward, ``(1 or K, B, *unit_shape)``."""
        self.awareness = weight
        if self.act_readout:
            from .output_side import readout_weights
            self.readout_weights = readout_weights(weight, self._readout_positions)
