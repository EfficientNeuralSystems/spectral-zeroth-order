# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Learning-rate scheduler (constant, as in the paper), with state that is saved in checkpoints."""

from __future__ import annotations

from typing import Any, Iterable

from omegaconf import DictConfig


def _validate_optimizer_like(optimizer: Any) -> None:
    """Validate that *optimizer* exposes the required optimizer interface.

    At minimum, an object must expose ``param_groups``, a list of dicts with
    an ``lr`` entry each.

    Args:
        optimizer: Optimizer-like object to validate.

    Raises:
        TypeError: If *optimizer* does not expose a usable optimizer interface.
    """
    if not hasattr(optimizer, "param_groups"):
        raise TypeError("Optimizer-like object must define a 'param_groups' attribute.")

    if not isinstance(optimizer.param_groups, list):
        raise TypeError(
            f"Expected optimizer.param_groups to be a list, got "
            f"{type(optimizer.param_groups).__name__}."
        )

    for group_idx, group in enumerate(optimizer.param_groups):
        if not isinstance(group, dict):
            raise TypeError(
                f"Expected param_groups[{group_idx}] to be a dict, got "
                f"{type(group).__name__}."
            )
        if "lr" not in group:
            raise TypeError(f"Parameter group {group_idx} does not define an 'lr' entry.")


def _get_current_lrs(optimizer: Any) -> list[float]:
    """Return the current learning rates for all parameter groups.

    Args:
        optimizer: Optimizer-like object.

    Returns:
        A list of current learning rates in parameter-group order.
    """
    return [float(group["lr"]) for group in optimizer.param_groups]


def _set_current_lrs(optimizer: Any, lrs: Iterable[float]) -> None:
    """Set the current learning rates for all parameter groups.

    Args:
        optimizer: Optimizer-like object.
        lrs: Learning rates in parameter-group order.

    Raises:
        ValueError: If the number of provided LRs does not match the number of
            parameter groups.
    """
    lr_list = [float(lr) for lr in lrs]

    if len(lr_list) != len(optimizer.param_groups):
        raise ValueError(
            "Number of learning rates does not match the number of parameter groups: "
            f"got {len(lr_list)} for {len(optimizer.param_groups)} groups."
        )

    for group, lr in zip(optimizer.param_groups, lr_list):
        group["lr"] = lr


class BaseLRScheduler:
    """Base class for factor-based epoch schedulers.

    The scheduler stores a snapshot of the optimizer's base learning rates and
    updates the current learning rates according to

        ``lr_i(epoch) = base_lr_i * factor(epoch)``

    for every parameter group ``i``.

    This base class assumes epoch-based stepping. A call to ``step()`` advances
    the scheduler by one epoch and immediately applies the corresponding factor
    to the optimizer.

    Args:
        optimizer: Optimizer-like object whose parameter-group learning rates
            should be scheduled.

    Raises:
        TypeError: If *optimizer* does not expose a usable optimizer interface.
        ValueError: If no parameter groups are found.
    """

    def __init__(self, optimizer: Any) -> None:
        _validate_optimizer_like(optimizer)

        self.optimizer = optimizer
        self.base_lrs = _get_current_lrs(optimizer)
        if len(self.base_lrs) == 0:
            raise ValueError("Scheduler requires at least one parameter group.")

        self.last_epoch = 0
        self.last_factor = self._compute_factor(epoch=0)
        self._apply_factor(self.last_factor)

    def _compute_factor(self, epoch: int) -> float:
        """Compute the multiplicative LR factor for a given epoch.

        Subclasses must override this method.

        Args:
            epoch: Epoch index for which to compute the LR factor.

        Returns:
            Multiplicative factor applied to all base LRs.

        Raises:
            NotImplementedError: Always, unless overridden by a subclass.
        """
        raise NotImplementedError

    def _apply_factor(self, factor: float) -> None:
        """Apply a multiplicative factor to all base learning rates.

        Args:
            factor: Multiplicative LR factor.
        """
        new_lrs = [base_lr * factor for base_lr in self.base_lrs]
        _set_current_lrs(self.optimizer, new_lrs)
        self.last_factor = float(factor)

    def step(self) -> None:
        """Advance the scheduler by one epoch and update learning rates."""
        self.last_epoch += 1
        factor = self._compute_factor(epoch=self.last_epoch)
        self._apply_factor(factor)

    def get_factor(self) -> float:
        """Return the last applied multiplicative LR factor.

        Returns:
            The current multiplicative LR factor.
        """
        return float(self.last_factor)

    def get_last_lr(self) -> list[float]:
        """Return the current learning rates of all parameter groups.

        Returns:
            A list of current learning rates in parameter-group order.
        """
        return _get_current_lrs(self.optimizer)

    def state_dict(self) -> dict[str, Any]:
        """Return the scheduler state (stored in checkpoints for exact resume).

        Returns:
            A dictionary containing the epoch counter, base LRs, and last factor.
        """
        return {
            "last_epoch": self.last_epoch,
            "base_lrs": list(self.base_lrs),
            "last_factor": self.last_factor,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load the scheduler state.

        Args:
            state_dict: State previously produced by ``state_dict()``.

        Raises:
            KeyError: If required keys are missing.
            ValueError: If the number of stored base LRs does not match the
                number of optimizer parameter groups.
        """
        required_keys = {"last_epoch", "base_lrs", "last_factor"}
        missing_keys = required_keys.difference(state_dict.keys())
        if missing_keys:
            raise KeyError(
                f"Missing required scheduler state keys: {sorted(missing_keys)}"
            )

        base_lrs = [float(lr) for lr in state_dict["base_lrs"]]
        if len(base_lrs) != len(self.base_lrs):
            raise ValueError(
                "Mismatch in number of base learning rates: "
                f"got {len(base_lrs)} for {len(self.base_lrs)} parameter groups."
            )

        self.base_lrs = base_lrs

        self.last_epoch = int(state_dict["last_epoch"])
        self.last_factor = float(state_dict["last_factor"])
        self._apply_factor(self.last_factor)

    def __repr__(self) -> str:
        """Return a readable string representation of the scheduler.

        Returns:
            A multi-line string summarising the scheduler configuration and
            current learning-rate state.
        """
        return (
            f"{self.__class__.__name__}(\n"
            f"  last_epoch={self.last_epoch},\n"
            f"  last_factor={self.last_factor},\n"
            f"  base_lrs={self.base_lrs},\n"
            f"  current_lrs={self.get_last_lr()}\n"
            f")"
        )


class ConstantLRScheduler(BaseLRScheduler):
    """Constant factor learning-rate scheduler.

    This scheduler keeps all parameter-group learning rates equal to

        ``base_lr_i * factor``

    for the entire duration of training.

    Args:
        optimizer: Optimizer-like object whose parameter-group learning rates
            should be scheduled.
        factor: Constant multiplicative factor applied to all base learning
            rates.

    Raises:
        ValueError: If *factor* is negative.
    """

    def __init__(self, optimizer: Any, factor: float = 1.0) -> None:
        if factor < 0.0:
            raise ValueError(f"factor must be non-negative, got {factor}.")
        self.factor = float(factor)
        super().__init__(optimizer)

    def _compute_factor(self, epoch: int) -> float:
        """Return the constant LR factor for all epochs.

        Args:
            epoch: Epoch index. Unused.

        Returns:
            The configured constant LR factor.
        """
        return self.factor

    def __repr__(self) -> str:
        """Return a readable string representation of the constant scheduler.

        Returns:
            A multi-line string summarising the scheduler configuration.
        """
        return (
            f"{self.__class__.__name__}(\n"
            f"  factor={self.factor},\n"
            f"  last_epoch={self.last_epoch},\n"
            f"  base_lrs={self.base_lrs},\n"
            f"  current_lrs={self.get_last_lr()}\n"
            f")"
        )


def make_scheduler(optimizer: Any, config: DictConfig) -> BaseLRScheduler:
    """Build a learning-rate scheduler from a Hydra/OmegaConf config.

    Expected config structure:

    .. code-block:: yaml

        scheduler:
          type: constant
          constant_factor: 1.0

    The function expects scheduler settings under ``config.scheduler``.

    Args:
        optimizer: Optimizer-like object whose parameter-group learning rates
            should be scheduled.
        config: The run config (reads its ``scheduler`` section).

    Returns:
        A configured scheduler instance.

    Raises:
        AttributeError: If required config sections or fields are missing.
        ValueError: If the scheduler name is unknown or required values are invalid.
    """
    if not hasattr(config, "scheduler"):
        raise AttributeError("Config is missing required section 'scheduler'.")

    scheduler_cfg = config.scheduler

    if not hasattr(scheduler_cfg, "type"):
        raise AttributeError("Config section 'scheduler' is missing required field 'type'.")

    scheduler_name = str(scheduler_cfg.type).lower()

    if scheduler_name == "constant":
        constant_factor = float(getattr(scheduler_cfg, "constant_factor", 1.0))
        return ConstantLRScheduler(
            optimizer=optimizer,
            factor=constant_factor,
        )

    raise ValueError(
        f"Unknown scheduler name {scheduler_name!r}. "
        "The only supported value is 'constant'."
    )