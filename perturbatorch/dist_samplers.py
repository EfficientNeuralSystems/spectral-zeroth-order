# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""The Gaussian perturbation sampler. Every (seed, parameter, step) has its own reproducible noise
stream, so a resumed run draws exactly the probes it would have drawn without the interruption."""

import torch

_MASK64 = 0xFFFFFFFFFFFFFFFF


def _splitmix64(x: int) -> int:
    """splitmix64 step: a bijection on 64-bit integers with good avalanche."""
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def _stream_prefix(seed: int, param_id: int, stream: int = 0) -> int:
    """Hash of the step-independent part of a noise key."""
    h = _splitmix64(int(seed) & _MASK64)
    h = _splitmix64(h ^ (int(param_id) & _MASK64))
    return _splitmix64(h ^ (int(stream) & _MASK64))


def _finalize_stream_seed(prefix: int, step: int) -> int:
    return _splitmix64(prefix ^ (int(step) & _MASK64))


def derive_stream_seed(seed: int, param_id: int, step: int, stream: int = 0) -> int:
    """64-bit generator seed for one (run seed, parameter, step, stream).

    Each component is folded in through a splitmix64 bijection, so for fixed
    (parameter, step, stream) distinct run seeds give distinct keys, and keys
    for different parameters/steps/streams behave like independent 64-bit
    draws (unlike XOR-combining, where seed 42/param 1 equals seed 43/param 0).
    Pure function of its arguments: deterministic and resume-safe.
    """
    return _finalize_stream_seed(_stream_prefix(seed, param_id, stream), step)


class NormalDistSampler:
    """Gaussian noise for the perturbation rules, reproducible per (run seed, parameter, step)."""

    def __init__(self, scale: float, seed: int = 1, num_samples: int = 1):
        """
        Args:
            scale: Noise standard deviation.
            seed: Base seed for deterministic sample generation.
            num_samples: Number of probes K per step (the paper's n).
        """
        self.seed = seed
        self.step_count = 0
        self.num_samples = num_samples
        self.scale = scale

        # Use id-based tracking for torch.nn.Parameter objects
        # WeakKeyDictionary doesn't work reliably with tensors
        self.param_ids: dict = {}  # id(parameter) (or an explicit key) -> int
        if not isinstance(self.num_samples, int) or isinstance(self.num_samples, bool) or self.num_samples < 1:
            raise ValueError("num_samples must be a positive integer")

    def get_param_id(self, parameter_or_key) -> int:
        """
        Return a stable integer id for a parameter, registering it on first call.

        Args:
            parameter_or_key: A parameter object, an explicit integer key, or an
                explicit ``(parameter id, offset)`` key for an extra stream of
                that parameter.

        Returns:
            A compact integer id unique within this sampler instance.
        """
        if isinstance(parameter_or_key, (int, tuple)):
            pid = parameter_or_key
        else:
            pid = id(parameter_or_key)
        if pid not in self.param_ids:
            self.param_ids[pid] = len(self.param_ids)
        return self.param_ids[pid]

    def _mixed_seed(self, param_id: int, stream: int = 0) -> int:
        """
        Derive the per-step, per-parameter generator seed.

        Args:
            param_id: Compact integer id for the parameter (from get_param_id).
            stream: Independent sub-stream index for auxiliary draws of the
                same parameter and step.

        Returns:
            A 64-bit seed from :func:`derive_stream_seed`.
        """
        return derive_stream_seed(self.seed, param_id, self.step_count, stream)

    def step(self) -> int:
        """
        Advance the internal step counter so the next sample call uses a fresh seed.

        Returns:
            The new step count.
        """
        self.step_count += 1
        return self.step_count

    @staticmethod
    def _sample_shape(parameter, batch_size):
        if batch_size is not None and (not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1):
            raise ValueError("batch_size must be a positive integer or None")
        return ((batch_size,) if batch_size is not None else ()) + tuple(parameter.shape)

    @staticmethod
    def _noise_dtype(parameter):
        return (torch.promote_types(parameter.dtype, torch.float32)
                if parameter.is_floating_point() else torch.get_default_dtype())

    def sample(
        self,
        parameter: torch.nn.Parameter,
        device: torch.device,
        key=None,
        batch_size: int | None = None,
    ) -> torch.Tensor:
        """
        Draw K i.i.d. Gaussian perturbations (one per probe), each with norm ≈ scale * √D.

        Args:
            parameter: The parameter tensor being perturbed.
            device: Target device for the sample.
            key: Optional key to override parameter-id-based seeding.
            batch_size: If set, draw an independent perturbation per batch
                element, giving shape ``(num_samples, batch_size, *shape)``.
                This is what makes a weight-space rule sample-wise: with one
                shared perturbation every per-sample loss differential is a
                projection of the same direction, so per-sample credit carries
                no extra information. With one draw per element the estimator
                averages ``batch_size`` independent probes per step, which is
                the whole variance advantage the node-perturbing rules enjoy.

        Returns:
            Tensor of shape (num_samples, *parameter.shape), or
            (num_samples, batch_size, *parameter.shape) when *batch_size*
            is given.
        """
        param_id = self.get_param_id(parameter if key is None else key)
        shape = self._sample_shape(parameter, batch_size)
        # Create full shape
        full_shape = (self.num_samples,) + shape
        # Create generator for deterministic seeding
        g = torch.Generator(device=device)
        seed = self._mixed_seed(param_id)
        g.manual_seed(seed)
        sample = torch.empty(full_shape, device=device, dtype=self._noise_dtype(parameter)).normal_(
            mean=0, std=1, generator=g
        )
        sample = self.scale * sample
        return sample
