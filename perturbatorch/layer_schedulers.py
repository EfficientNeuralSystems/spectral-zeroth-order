# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Per-batch layer scheduling for perturbation-based learning.

A ``LayerPerturbScheduler`` decides which converted layers in a ``PerturbNet``
inject noise / receive gradient updates on each training batch.  Modes
supported:

* ``simultaneous`` — every layer is perturbed and updated on every batch from
  one set of probes.
* ``sequential``   — the paper's iterative schedule (the configs' default): all
  layers train every batch via one perturbed pass per layer (L passes for L
  layers), one active layer each.  Within each batch the order is always
  0→1→…→L-1 (see __enter__).

The scheduler acts as a context manager and does not permanently own the layers.
Within the ``with`` block, each perturbed layer's ``forward`` and
``update_grads`` are gated on ``self.active``. After exiting the block,
states are safely reset to active.
"""

from __future__ import annotations

from typing import Sequence


VALID_MODES = ("simultaneous", "sequential")


class LayerPerturbScheduler:
    """Activate a subset of perturbed layers per training batch.

    Args:
        mode: ``"simultaneous"`` or ``"sequential"``.
    """

    def __init__(self, mode: str = "simultaneous") -> None:
        mode = str(mode).lower()
        if mode not in VALID_MODES:
            raise ValueError(
                f"Invalid layer_schedule mode {mode!r}; expected one of {VALID_MODES}"
            )
        self.mode = mode
        self._cursor = 0
        self._last_active_indices: list[int] = []

        self._current_context_layers: Sequence | None = None

    def step_cursor(self) -> list[int]:
        """Activate the next layer of a sequential step and return the active indices (``[layer]``)."""
        assert len(self._current_context_layers) > 0, "Cursor step called outside of active context or with empty layer list"
        old_cursor = self._cursor
        self._cursor = (self._cursor + 1) % len(self._current_context_layers)
        return self.update_layer_states(self._current_context_layers, [old_cursor])

    def __call__(self, layers: Sequence) -> LayerPerturbScheduler:
        """Prepare the context manager for a forward-backward pass."""
        self._current_context_layers = layers
        return self

    def __enter__(self) -> list[int]:
        """Apply active state to layers based on schedule."""
        layers = self._current_context_layers
        if layers is None:
            raise RuntimeError("LayerPerturbScheduler context used without __call__(layers)")

        n = len(layers)
        if n == 0:
            self._last_active_indices = []
            return []

        if self.mode == "simultaneous":
            chosen = list(range(n))
        elif self.mode == "sequential":
            # __enter__ always starts at layer 0; PerturbNet.train_step then
            # calls step_cursor() after each of the L passes to activate layers
            # 1…L-1 in turn within the SAME batch.  Every layer therefore
            # trains every batch; only the intra-batch ordering is fixed
            # (always 0→1→…→L-1); a rotating start index would change the
            # update order and with it the numbers.
            chosen = [0]
            self._cursor = 1  # prime so first step_cursor() activates layer 1

        chosen = sorted(list(set(chosen)))
        return self.update_layer_states(layers, chosen)

    def update_layer_states(self, layers: Sequence, chosen: list[int]) -> list[int]:
        """Set active states on the given layers according to the current schedule."""
        if layers is None:
            raise RuntimeError("LayerPerturbScheduler.update_layer_states called without layers")
        if len(layers) == 0:
            return []

        for i, layer in enumerate(layers):
            # The active layer isolates gradient updates.
            layer.active = i in chosen

        self._last_active_indices = chosen
        return self._last_active_indices

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Safely clean up active states to prevent eval leakage."""
        if self._current_context_layers is not None:
            for layer in self._current_context_layers:
                layer.active = True
        self._current_context_layers = None

    @property
    def last_active_indices(self) -> list[int]:
        """Indices activated by the most recent step call."""
        return list(self._last_active_indices)
