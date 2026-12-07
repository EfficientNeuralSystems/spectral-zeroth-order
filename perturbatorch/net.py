# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""The networks of the paper (MLP for Fashion-MNIST, CNN for CIFAR-10) and PerturbNet, which runs the
clean and perturbed forward passes of a training step and hands each layer its credit."""

from .dist_samplers import NormalDistSampler
from .conversion import check_act_fn_grad_support, convert_model
from .activation import ActivationLayer
from .maxpool import MaxPoolConvLayer
from .layer_schedulers import LayerPerturbScheduler
import torch
import numpy
import omegaconf
from . import utils
from typing import Sequence, cast


def construct_net(
    in_shape: int | tuple,
    out_shape: int | tuple,
    config: omegaconf.DictConfig,
    device: torch.device | str,
) -> torch.nn.Module:
    """Build and return a network from a Hydra config, optionally wrapped in ``PerturbNet``.

    Dispatches on ``config.task.network.type`` to construct the appropriate
    ``BPBaseNet`` subclass, moves it to *device*, then wraps it in a
    ``PerturbNet`` if the learning rule requires perturbation-based training.

    Args:
        in_shape: Input shape — an int for flat inputs or a tuple ``(C, H, W)``
            for spatial inputs.
        out_shape: Output shape — an int or tuple; flattened to a single int
            for linear output heads.
        config: Hydra ``DictConfig`` with ``task.network`` and ``learning``
            sub-configs.
        device: Target compute device.

    Returns:
        A ``BPBaseNet`` subclass (for BP) or a ``PerturbNet``-wrapped module
        (for perturbation-based rules).

    Raises:
        ValueError: If ``config.task.network.type`` or ``config.learning.rule``
            is not recognised.
    """
    model: torch.nn.Module
    # make the model based on the network type
    if config.task.network.type.lower() == "mlp":
        model = BPLinearNet(
            in_shape=in_shape,
            out_shape=out_shape,
            hidden_sizes=config.task.network.hidden_layer_sizes,
            layer_type=torch.nn.Linear,
            activation_function=torch.nn.LeakyReLU(),
            bias=config.task.network.bias,
            device=device,
        )
    elif config.task.network.type.lower() == "conv":
        model = BPConvNet(
            in_shape=in_shape,
            out_shape=out_shape,
            channel_sizes=config.task.network.channel_sizes,
            hidden_sizes=config.task.network.hidden_layer_sizes,
            linear_layer_type=torch.nn.Linear,
            activation_function=torch.nn.LeakyReLU(),
            bias=config.task.network.bias,
            kernel_size=config.task.network.kernel_sizes,
            stride=config.task.network.strides,
            padding=config.task.network.paddings,
            max_pooling=config.task.network.max_pooling,
            bottleneck_channels=config.task.network.get("bottleneck_channels", None),
            device=device,
        )
    else:
        raise ValueError(f"Invalid network type {config.task.network.type}")
    model.to(device)

    # convert the model to the perturbed equivalent
    if config.learning.rule.lower() in [
        "np",
        "szoinf",
        "wp",
        "szo1",
        "ntwp",
    ]:
        model = PerturbNet(
            model,
            config.learning.rule.lower(),
            config.learning.noise,
            grad_clip=config.learning.get("grad_clip", 0.0),
            grad_clip_adaptive={key: config.learning.get(f"grad_clip_adaptive_{key}", default)
                                for key, default in (("factor", 5.0), ("warmup", 50), ("window", 100))},
            input_selection=config.learning.get("input_selection", "energy_weighted_mean"),
            batch_mode=config.learning.get("batch_mode", None),
            layer_schedule=config.learning.get("layer_schedule", None),
            seed=config.get("seed", None),
            credit=config.learning.get("credit", "native"),
        )

    elif config.learning.rule.lower() == "bp":
        check_act_fn_grad_support("bp", config.learning.get("noise", None))
    else:
        raise ValueError(f"Invalid learning rule {config.learning.rule}")

    return model


def _flatten_stages(network: torch.nn.Sequential) -> list[torch.nn.Module]:
    """Top-level stages of *network*, with nested ``nn.Sequential`` containers expanded."""
    stages = []
    for module in network:
        stages.extend(_flatten_stages(module) if isinstance(module, torch.nn.Sequential) else [module])
    return stages


class PerturbNet(torch.nn.Module):
    """Wraps a ``BPBaseNet`` for perturbation-based learning (NP, WP, NTWP, SZO1, SZOINF).

    Handles the forward pass that produces both clean and noisy outputs in a
    single batched call, and provides ``train_step`` / ``test_step`` that
    implement the perturbation gradient update without autograd.
    """

    def __init__(
        self,
        network: torch.nn.Module,
        method: str,
        noise_config: omegaconf.DictConfig,
        grad_clip=0.0,
        input_selection: str = "energy_weighted_mean",
        batch_mode: bool | None = None,
        layer_schedule: omegaconf.DictConfig | dict | None = None,
        seed: int | None = None,
        credit: str = "native",
        grad_clip_adaptive: dict | None = None,
    ) -> None:
        """Wrap *network* for perturbation-based learning.

        Args:
            network: A ``BPBaseNet`` (or any ``nn.Module``) whose layers will
                be converted to their perturbed equivalents via
                ``convert_model``.
            method: Learning rule identifier, e.g. ``"np"``, ``"wp"``,
                ``"szo1"``.
            noise_config: Hydra ``DictConfig`` sub-config with at least
                ``scale`` and ``num_samples``.
            grad_clip: ``"adaptive"`` or 0 (off), passed to each layer.
            grad_clip_adaptive: ``factor`` / ``warmup`` / ``window`` for
                ``grad_clip="adaptive"`` (ignored otherwise).
            input_selection: Strategy for choosing the representative input a* (SZOINF).
            batch_mode: Override the per-layer ``batch_mode`` flag (per-sample
                credit: an independent perturbation per batch element) for the
                rules that support it (NP, WP, SZOINF, SZO1). ``None`` keeps each
                layer's own default (NP: True; WP, SZOINF, SZO1: False).
            layer_schedule: Optional sub-config selecting which layers
                perturb on each batch.  Keys: ``mode``
                (``simultaneous``/``sequential``) and ``reuse_clean``.  ``None``
                defaults to ``simultaneous`` (every layer every batch).
                ``reuse_clean`` (``auto`` default / ``true`` / ``false``; one
                active layer per pass) computes the clean pass once per step
                and, per pass, reruns only the active layer's stage on clean +
                noisy rows and the noisy rows downstream of it. Estimates are
                unchanged up to float rounding; see ``_reuse_clean_forward``.
                ``auto`` uses it whenever ``_reuse_clean_problems`` is empty;
                the resolved choice is ``self.reuse_clean``.
            seed: Base seed for the perturbation sampler (the run seed).
                Different seeds give different noise streams; ``None`` uses 1.
            credit: Granularity of the loss differential handed to
                ``update_grads``. ``"native"`` passes the per-sample
                differential through and lets each rule collapse it however it
                collapses it. ``"batch_scalar"`` (per-batch credit) replaces it
                with its batch mean, broadcast back, so every rule receives one
                scalar per probe regardless of batch size.
        """
        super(PerturbNet, self).__init__()

        if credit not in ("native", "batch_scalar"):
            raise ValueError(
                f"unknown credit mode {credit!r}; expected 'native' or 'batch_scalar'"
            )
        self.credit = credit
        # Free each layer's per-step tensors (learning/base.py STEP_STATE) right
        # after its update; False keeps them for inspection (tests, debugging).
        self.free_layer_state = True

        self.noise_config = noise_config
        self.method = method.lower()
        self.dist_sampler = NormalDistSampler(
            scale=noise_config.scale,
            num_samples=noise_config.num_samples,
            seed=1 if seed is None else seed,  # 1 keeps minimal/test configs working
        )
        self.network = convert_model(
            network,
            method=method,
            noise_config=noise_config,
            dist_sampler=self.dist_sampler,
            grad_clip=grad_clip,
            grad_clip_adaptive=grad_clip_adaptive,
            input_selection=input_selection,
            batch_mode=batch_mode,
        ).network

        # Cache a flat, forward-ordered list of converted layers so the
        # scheduler can index into them each batch without re-walking the tree.
        self._perturbed_layers: list[torch.nn.Module] = []
        self._collect_perturbed_layers(self.network, self._perturbed_layers)

        ls_cfg = layer_schedule if layer_schedule is not None else {}
        if hasattr(ls_cfg, "get"):
            ls_get = ls_cfg.get
        else:
            ls_get = lambda k, d=None: ls_cfg[k] if k in ls_cfg else d  # noqa: E731
        self.layer_scheduler = LayerPerturbScheduler(mode=ls_get("mode", "simultaneous"))
        # Initialize active flags for the first eval pass that may run before
        # any train_step (e.g. epoch-0 evaluation in run.py).
        for layer in self._perturbed_layers:
            layer.active = True

        # reuse_clean: "auto" (default) uses it whenever supported, true
        # requires it (unsupported setups raise), false keeps the full passes.
        setting = ls_get("reuse_clean", "auto")
        setting = str(setting).lower() if setting is not None else "false"
        if setting not in ("auto", "true", "false"):
            raise ValueError(f"layer_schedule.reuse_clean must be auto, true or false, got {setting!r}")
        problems = self._reuse_clean_problems() if setting != "false" else []
        if setting == "true" and problems:
            raise ValueError("layer_schedule.reuse_clean is not supported here: " + "; ".join(problems))
        self.reuse_clean = setting != "false" and not problems
        if self.reuse_clean:
            self._stages = _flatten_stages(self.network)
            stage_of = {id(m): k for k, stage in enumerate(self._stages) for m in stage.modules()}
            self._layer_stage = [stage_of[id(layer)] for layer in self._perturbed_layers]

    #: Rules whose inactive layers are plain ops on any number of rows and
    #: whose active layers read only their own input and noise.
    _REUSE_CLEAN_RULES = frozenset({"wp", "np", "ntwp", "szo1", "szoinf"})

    def _reuse_clean_problems(self) -> list[str]:
        """Reasons reuse_clean cannot reproduce the full passes here (empty if it can)."""
        problems = []
        if self.layer_scheduler.mode != "sequential":
            problems.append(f"layer_schedule.mode is {self.layer_scheduler.mode!r}; "
                            "it needs one active layer per pass (sequential)")
        if self.method not in self._REUSE_CLEAN_RULES:
            problems.append(f"rule {self.method!r} is not one of {sorted(self._REUSE_CLEAN_RULES)}")
        if not isinstance(self.network, torch.nn.Sequential):
            problems.append("the network is not an nn.Sequential of stages")
        modules = list(self.network.modules())
        if any(isinstance(m, torch.nn.modules.dropout._DropoutNd) for m in modules):
            problems.append("the network contains dropout")
        return problems

    def _clean_stage_inputs(self, data: torch.Tensor) -> list[torch.Tensor]:
        """Clean pass with every layer inactive: the input of each stage, then the output."""
        active = [layer.active for layer in self._perturbed_layers]
        for layer in self._perturbed_layers:
            layer.active = False
        try:
            acts = [data]
            for stage in self._stages:
                acts.append(stage(acts[-1]))
        finally:
            for layer, flag in zip(self._perturbed_layers, active):
                layer.active = flag
        return acts

    def _reuse_clean_forward(self, stage_inputs: list[torch.Tensor]) -> torch.Tensor:
        """Clean + noisy output for the one active layer, reusing the clean pass.

        Equivalent to ``self(data)`` with one active layer: upstream of the
        active layer's stage the noisy copies equal the clean rows, and
        downstream the clean rows equal the cached clean pass (weights do not
        change within a step). So only the active stage runs on clean + noisy
        rows, and only the noisy rows continue from there.
        """
        (idx,) = self.layer_scheduler.last_active_indices
        k = self._layer_stage[idx]
        clean_in, clean_out = stage_inputs[k], stage_inputs[-1]
        x = clean_in.repeat(self.noise_config.num_samples + 1, *[1] * (clean_in.dim() - 1))
        # The active layer's noisy rows are exact copies of its clean rows here (it is the stage's
        # perturbed layer), so it can skip comparing them (a host sync per call).
        active = self._perturbed_layers[idx]
        active.noisy_rows_are_clean = True
        try:
            noisy = self._stages[k](x)[len(clean_in):]
        finally:
            active.noisy_rows_are_clean = False
        for stage in self._stages[k + 1:]:
            noisy = stage(noisy)
        return torch.cat([clean_out, noisy], dim=0)

    def _collect_perturbed_layers(
        self, module: torch.nn.Module, out: list[torch.nn.Module]
    ) -> None:
        """Recursively gather every child that exposes ``update_grads``.

        The forward order matches the order in which submodules are
        registered, which mirrors the order in which they execute inside
        an ``nn.Sequential``.
        """
        for child in module.children():
            if len(list(child.children())) > 0:
                self._collect_perturbed_layers(child, out)
            if hasattr(child, "update_grads"):
                out.append(child)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass, producing clean + noisy outputs during training.

        ``@torch.no_grad()`` is used (not inference_mode) so that the tensors
        created here stay ordinary tensors that can later be updated in place.
        Perturbation-based rules do not use autograd; gradients are computed
        manually in ``train_step`` and applied via
        ``apply_grad_scaling_to_noise_layers``.

        During training the returned tensor is ``(num_samples + 1) * batch``
        long: index ``[:batch]`` is the clean output, subsequent slices are
        noisy outputs.  During eval only the clean batch is returned.

        Args:
            x: Input tensor of shape ``(batch, *input_dims)``.

        Returns:
            Network output tensor.
        """
        if self.training:
            x = x.repeat(
                self.noise_config.num_samples + 1,
                *[1 for _ in range(len(x.shape) - 1)],
            )
        return self.network(x)

    def apply_grad_scaling_to_noise_layers(self, scaling: torch.Tensor) -> None:
        """Apply *scaling* to all perturbed layers via their ``update_grads`` method.

        Args:
            scaling: Loss-differential tensor ``(num_samples, batch)`` used to
                scale the noise gradients.
        """
        for layer in self._perturbed_layers:
            layer.update_grads(scaling)
            if self.free_layer_state and hasattr(layer, "release_step_state"):
                # Free this pass's per-step tensors before the next layer's pass.
                layer.release_step_state()

    @torch.no_grad()
    def train_step(
        self,
        data: torch.Tensor,
        target: torch.Tensor,
        onehots: torch.Tensor,
        loss_func,
    ) -> float:
        """Perform one perturbation-based training step.

        ``@torch.no_grad()`` (not inference_mode) is used so that gradient
        tensors set by ``update_grads`` are normal (mutable) tensors that the
        optimizer can zero in-place on the next iteration. Autograd is still
        not used — gradients are computed analytically and injected directly via
        ``apply_grad_scaling_to_noise_layers``.

        Args:
            data: Input batch of shape ``(batch, *input_dims)``.
            target: Target labels/values for the batch.
            onehots: One-hot encoded targets (required by the loss function).
            loss_func: Callable ``(output, target, onehots) -> Tensor`` that
                returns per-sample losses.

        Returns:
            Mean clean loss for this batch as a Python float.
        """
        self.train()
        self.dist_sampler.step()

        with self.layer_scheduler(self._perturbed_layers):
            if self.layer_scheduler.mode == "sequential":
                # One pass per layer, perturbing only that layer.
                n_passes = len(self._perturbed_layers)
            else:
                # Perturbing all layers simultaneously
                n_passes = 1
            assert n_passes == 1 or self.layer_scheduler.mode == "sequential"
            reuse = self.reuse_clean
            if reuse:
                stage_inputs = self._clean_stage_inputs(data)
            for _ in range(n_passes):
                output = self._reuse_clean_forward(stage_inputs) if reuse else self(data)
                # Compute all (num_samples+1) losses in one vectorised call instead
                # of a Python loop of K+1 separate calls.
                B = len(data)
                K = self.noise_config.num_samples
                target_rep = target.repeat(K + 1)
                onehots_rep = onehots.repeat(K + 1, 1)
                all_losses = loss_func(output, target_rep, onehots_rep).reshape(K + 1, B)
                clean_loss = all_losses[0]
                noisy_losses = all_losses[1:]

                loss_differential = clean_loss[None, :] - noisy_losses
                if self.credit == "batch_scalar":
                    # Collapse to one scalar per probe, broadcast back over the
                    # batch, so every rule receives one scalar per probe
                    # regardless of batch size. Only the differential is
                    # collapsed — normalizations stay per-sample. This is a
                    # no-op for the shared-probe weight rules (WP, SZO-kappa with
                    # batch_mode false), whose update means over the batch.
                    loss_differential = (
                        loss_differential.mean(dim=1, keepdim=True)
                        .expand_as(loss_differential)
                        .contiguous()
                    )
                self.apply_grad_scaling_to_noise_layers(-loss_differential)
                self.layer_scheduler.step_cursor()

        # Pre-update clean outputs, for running train accuracy (utils.train);
        # a copy, so the full (K + 1) * B output is not kept alive.
        self.last_clean_output = output[: len(data)].detach().clone()
        return clean_loss.mean().item()

    @torch.inference_mode()
    def test_step(
        self,
        data: torch.Tensor,
        target: torch.Tensor,
        onehots: torch.Tensor,
        loss_func,
    ) -> tuple[float, torch.Tensor]:
        """Evaluate the model on a single batch without gradient computation.

        Args:
            data: Input batch.
            target: Target labels/values.
            onehots: One-hot encoded targets.
            loss_func: Callable ``(output, target, onehots) -> Tensor``.

        Returns:
            ``(mean_loss, clean_output)`` where *clean_output* has the same
            batch size as *data*.
        """
        self.eval()
        output = self(data)
        loss = torch.mean(
            loss_func(output[: len(data)], target, onehots)
        ).item()  # mean batch loss
        return loss, output[: len(data)]


class BPBaseNet(torch.nn.Module):
    """Abstract base class for all backprop-compatible network wrappers.

    Subclasses must build ``self.network`` (an ``nn.Sequential`` or equivalent)
    inside ``make_network()``, which is called at the end of ``__init__``.
    """

    def __init__(self) -> None:
        super(BPBaseNet, self).__init__()

    def make_network(self) -> None:
        """Build ``self.network``.  Must be implemented by subclasses."""
        raise NotImplementedError("This is a base class")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def train_step(
        self,
        data: torch.Tensor,
        target: torch.Tensor,
        onehots: torch.Tensor,
        loss_func,
    ) -> float:
        """Perform one standard backprop training step.

        Args:
            data: Input batch.
            target: Target labels/values.
            onehots: One-hot encoded targets.
            loss_func: Callable ``(output, target, onehots) -> Tensor``.

        Returns:
            Mean loss for this batch as a Python float.
        """
        self.train()
        output = self(data)
        # Pre-update outputs, for running train accuracy (utils.train).
        self.last_clean_output = output[: len(data)].detach().clone()
        loss = loss_func(output[: len(data)], target, onehots)
        total_loss = loss.mean()
        total_loss.backward()

        return total_loss.item()

    @torch.inference_mode()
    def test_step(
        self,
        data: torch.Tensor,
        target: torch.Tensor,
        onehots: torch.Tensor,
        loss_func,
    ) -> tuple[float, torch.Tensor]:
        """Evaluate the model on a single batch.

        Args:
            data: Input batch.
            target: Target labels/values.
            onehots: One-hot encoded targets.
            loss_func: Callable ``(output, target, onehots) -> Tensor``.

        Returns:
            ``(mean_loss, output)`` tuple.
        """
        self.eval()
        output = self(data)
        loss = torch.mean(
            loss_func(output, target, onehots)
        ).item()  # mean batch loss
        return loss, output


class BPLinearNet(BPBaseNet):
    """Fully-connected MLP wrapped as a ``BPBaseNet``.

    Layers are built as ``ActivationLayer`` wrappers around ``torch.nn.Linear``
    so they can be converted to perturbation-compatible equivalents.
    """

    def __init__(
        self,
        in_shape: int | Sequence = 28 * 28,
        out_shape: int | Sequence = 10,
        hidden_sizes: int | Sequence | None = 1000,
        layer_type=torch.nn.Linear,
        activation_function=torch.nn.LeakyReLU(),
        bias: bool = True,
        device: torch.device | str = "cpu",
    ) -> None:
        """Build a fully-connected MLP.

        Args:
            in_shape: Input dimensionality — an int or a tuple (flattened
                automatically).
            out_shape: Output dimensionality — an int or a tuple (flattened).
            hidden_sizes: Hidden layer widths.  ``None`` or ``[]`` means no
                hidden layers (linear model).  A single int is treated as one
                hidden layer.
            layer_type: Linear layer class to use (must be
                ``torch.nn.Linear``).
            activation_function: Activation applied after each hidden layer.
            bias: Whether linear layers include a bias term.
            device: Target compute device.
        """
        super(BPLinearNet, self).__init__()

        # check if in_shape is an int or a tuple
        if isinstance(in_shape, int):
            self.in_shape = in_shape
        elif isinstance(in_shape, tuple):
            self.in_shape = numpy.prod(in_shape)

        # check if out_shape is an int or a tuple
        if isinstance(out_shape, int):
            self.out_shape = out_shape
        elif isinstance(out_shape, tuple):
            self.out_shape = numpy.prod(out_shape)

        assert hidden_sizes is None or isinstance(
            hidden_sizes, (int, Sequence)
        ), "hidden_sizes must be None or an int or a Sequence"
        if hidden_sizes is None:
            self.hidden_sizes: list[int] = []
        elif isinstance(hidden_sizes, int):
            self.hidden_sizes = [hidden_sizes]
        elif isinstance(hidden_sizes, omegaconf.listconfig.ListConfig):
            self.hidden_sizes = cast(
                list[int], omegaconf.OmegaConf.to_object(hidden_sizes)
            )
        else:
            self.hidden_sizes = list(hidden_sizes)

        assert layer_type in [torch.nn.Linear]
        self.layer_type = layer_type
        self.activation_function = activation_function
        self.bias = bias
        self.device = device

        self.make_network()

    def make_network(self) -> None:
        """Build ``self.network`` from the stored configuration."""
        self.layers: list[torch.nn.Module] = [torch.nn.Flatten()]

        linear_layers = build_linear_layers(
            self.in_shape,
            self.hidden_sizes,
            self.out_shape,
            self.layer_type,
            self.activation_function,
            self.bias,
        )
        self.layers.extend(linear_layers)
        self.network = torch.nn.Sequential(*self.layers).to(self.device)


class BPConvNet(BPBaseNet):
    """Convolutional network with an optional MLP head, wrapped as a ``BPBaseNet``.

    Each conv block consists of two ``Conv2d`` layers; the second optionally
    includes max-pooling via ``MaxPoolConvLayer``.
    """

    def __init__(
        self,
        in_shape: Sequence = (1, 28, 28),
        out_shape: int | Sequence = 10,
        channel_sizes: int | Sequence = 32,
        hidden_sizes: int | Sequence | None = (1000, 1000),
        linear_layer_type=torch.nn.Linear,
        activation_function=torch.nn.LeakyReLU(),
        bias: bool = True,
        kernel_size: int | Sequence = 3,
        stride: int | Sequence = 1,
        padding: int | Sequence = 1,
        max_pooling: bool = True,
        device: torch.device | str = "cpu",
        bottleneck_channels: int | None = None,
    ) -> None:
        """Build a convolutional network.

        Args:
            in_shape: Input shape ``(C, H, W)``.
            out_shape: Output dimensionality — an int or tuple (flattened).
            channel_sizes: Number of output channels per conv block.  A single
                int is treated as one block.
            hidden_sizes: Widths of hidden MLP head layers after flattening.
                ``None`` or ``[]`` keeps only the final linear classifier.
            linear_layer_type: Linear layer class for the MLP head.
            activation_function: Activation applied after each layer.
            bias: Whether layers include bias terms.
            kernel_size: Kernel size(s) per conv block; broadcast from int if
                needed.
            stride: Stride(s) per conv block.
            padding: Padding(s) per conv block.
            max_pooling: If ``True``, the second conv in each block uses
                ``MaxPoolConvLayer`` with 2×2 max pooling.
            bottleneck_channels: Optional 1×1 conv before the readout, reducing
                classifier parameters while retaining spatial layout.
            device: Target compute device.
        """
        super(BPConvNet, self).__init__()

        self.in_shape = in_shape
        # check if out_shape is an int or a tuple
        if isinstance(out_shape, int):
            self.out_shape = out_shape
        elif isinstance(out_shape, tuple):
            self.out_shape = numpy.prod(out_shape)

        assert isinstance(in_shape, tuple) and len(in_shape) == 3

        assert isinstance(
            channel_sizes, (int, Sequence)
        ), "channel_sizes must be an int or tuple or ListConfig"
        if isinstance(channel_sizes, int):
            self.channel_sizes: list[int] = [channel_sizes]
        elif isinstance(channel_sizes, omegaconf.listconfig.ListConfig):
            self.channel_sizes = cast(
                list[int], omegaconf.OmegaConf.to_object(channel_sizes)
            )
        else:
            self.channel_sizes = list(channel_sizes)

        assert hidden_sizes is None or isinstance(
            hidden_sizes, (int, Sequence)
        ), "hidden_sizes must be None or an int or a Sequence"
        if hidden_sizes is None:
            self.hidden_sizes: list[int] = []
        elif isinstance(hidden_sizes, int):
            self.hidden_sizes = [hidden_sizes]
        elif isinstance(hidden_sizes, omegaconf.listconfig.ListConfig):
            self.hidden_sizes = cast(
                list[int], omegaconf.OmegaConf.to_object(hidden_sizes)
            )
        else:
            self.hidden_sizes = list(hidden_sizes)

        if isinstance(kernel_size, int):
            self.kernel_size: list[int] = [kernel_size] * len(self.channel_sizes)
        elif isinstance(kernel_size, omegaconf.listconfig.ListConfig):
            self.kernel_size = cast(
                list[int], omegaconf.OmegaConf.to_object(kernel_size)
            )
        else:
            self.kernel_size = list(kernel_size)
        assert len(self.kernel_size) == len(
            self.channel_sizes
        ), "kernel_size must be a single int or a list of ints with the same length as channel_sizes"

        if isinstance(stride, int):
            self.stride: list[int] = [stride] * len(self.channel_sizes)
        elif isinstance(stride, omegaconf.listconfig.ListConfig):
            self.stride = cast(list[int], omegaconf.OmegaConf.to_object(stride))
        else:
            self.stride = list(stride)
        assert len(self.stride) == len(
            self.channel_sizes
        ), "stride must be a single int or a list of ints with the same length as channel_sizes"

        if isinstance(padding, int):
            self.padding: list[int] = [padding] * len(self.channel_sizes)
        elif isinstance(padding, omegaconf.listconfig.ListConfig):
            self.padding = cast(list[int], omegaconf.OmegaConf.to_object(padding))
        else:
            self.padding = list(padding)
        assert len(self.padding) == len(
            self.channel_sizes
        ), "padding must be a single int or a list of ints with the same length as channel_sizes"

        assert linear_layer_type in [torch.nn.Linear]
        self.linear_layer_type = linear_layer_type
        self.activation_function = activation_function
        self.bias = bias
        self.device = device
        self.max_pooling = max_pooling
        if bottleneck_channels is not None and (
            not isinstance(bottleneck_channels, int) or bottleneck_channels < 1
        ):
            raise ValueError("bottleneck_channels must be a positive integer or None")
        self.bottleneck_channels = bottleneck_channels

        self.make_network()

    def make_network(self) -> None:
        self.layers: list[torch.nn.Module] = []

        conv_layers, out_shape = build_conv_blocks(
            self.in_shape,
            self.channel_sizes,
            self.activation_function,
            self.bias,
            self.kernel_size,
            self.stride,
            self.padding,
            self.max_pooling,
        )
        self.layers.extend(conv_layers)
        if self.bottleneck_channels is not None:
            self.layers.append(ActivationLayer(
                torch.nn.Conv2d(out_shape[0], self.bottleneck_channels, kernel_size=1, bias=self.bias),
                self.activation_function,
            ))
            out_shape = (self.bottleneck_channels, *out_shape[1:])
        self.layers.append(torch.nn.Flatten())
        flattened_shape = int(numpy.prod(out_shape))
        linear_layers = build_linear_layers(
            flattened_shape,
            self.hidden_sizes,
            self.out_shape,
            self.linear_layer_type,
            self.activation_function,
            self.bias,
        )

        self.layers.extend(linear_layers)
        self.network = torch.nn.Sequential(*self.layers).to(self.device)


def build_linear_layers(
    in_shape: int,
    hidden_sizes: Sequence[int],
    out_shape: int,
    layer_type: torch.nn.Module,
    activation_function: torch.nn.Module,
    bias: bool = True,
    **layer_kwargs,
) -> list[torch.nn.Module]:
    """Build a list of ``ActivationLayer``-wrapped linear layers.

    Produces one ``ActivationLayer`` per hidden size (with *activation_function*)
    plus a final output ``ActivationLayer`` without activation.

    Args:
        in_shape: Input feature dimensionality.
        hidden_sizes: Widths of intermediate hidden layers.  Empty means no
            hidden layers (direct input-to-output mapping).
        out_shape: Output feature dimensionality.
        layer_type: Linear layer class (e.g. ``torch.nn.Linear``).
        activation_function: Activation applied after each hidden layer.
        bias: Whether layers include bias terms.
        **layer_kwargs: Extra keyword arguments forwarded to *layer_type*.

    Returns:
        List of ``ActivationLayer`` modules ready for use in ``nn.Sequential``.
    """
    layers = []
    in_dim = in_shape
    for hidden_size in hidden_sizes:
        activation_layer = ActivationLayer(
            layer_type(
                in_dim,
                hidden_size,
                bias=bias,
                **layer_kwargs,
            ),
            activation_function,
        )
        layers.append(activation_layer)
        in_dim = hidden_size
    activation_layer = ActivationLayer(
        layer_type(
            in_dim,
            out_shape,
            bias=bias,
            **layer_kwargs,
        ),
    )
    layers.append(activation_layer)
    return layers


def build_conv_blocks(
    in_shape: tuple,
    channel_sizes: Sequence[int],
    activation_function: torch.nn.Module,
    bias: bool,
    kernel_size: Sequence,
    stride: Sequence,
    padding: Sequence,
    max_pooling: bool,
    **layer_kwargs,
) -> tuple[list[torch.nn.Module], tuple[int, int, int]]:
    """Build a list of convolutional blocks and track the output spatial shape.

    Each block contains two convolution layers.  If *max_pooling* is ``True``,
    the second layer is wrapped in ``MaxPoolConvLayer`` with 2×2 pooling.

    Args:
        in_shape: Input shape ``(C, H, W)``.
        channel_sizes: Output channels for each block.
        activation_function: Activation applied after each layer.
        bias: Whether layers include bias terms.
        kernel_size: Kernel size per block (one entry per block).
        stride: Stride per block.
        padding: Padding per block.
        max_pooling: If ``True``, second conv in each block uses
            ``MaxPoolConvLayer`` with 2×2 max-pooling.
        **layer_kwargs: Extra keyword arguments forwarded to the conv layer.

    Returns:
        ``(layers, out_shape)`` where *layers* is a list of ``ActivationLayer``
        modules and *out_shape* is ``(channels, height, width)`` after all
        blocks.
    """
    layers = []
    in_channels = in_shape[0]
    in_height = in_shape[1]
    in_width = in_shape[2]
    for i, channel_size in enumerate(channel_sizes):
        # First convolution layer
        layers.append(
            ActivationLayer(
                torch.nn.Conv2d(
                    in_channels,
                    channel_size,
                    kernel_size=kernel_size[i],
                    stride=stride[i],
                    padding=padding[i],
                    bias=bias,
                    **layer_kwargs,
                ),
                activation_function,
            )
        )
        in_channels = channel_size
        in_height = utils.conv_layer_shape_change(
            in_height, kernel_size[i], stride[i], padding[i], 1
        )
        in_width = utils.conv_layer_shape_change(
            in_width, kernel_size[i], stride[i], padding[i], 1
        )

        # Second convolution layer
        if max_pooling:
            layers.append(
                ActivationLayer(
                    MaxPoolConvLayer(
                        torch.nn.Conv2d(
                            in_channels,
                            channel_size,
                            kernel_size=kernel_size[i],
                            stride=stride[i],
                            padding=padding[i],
                            bias=bias,
                            **layer_kwargs,
                        ),
                        maxpool=torch.nn.MaxPool2d(
                            kernel_size=2, stride=2, return_indices=True
                        ),
                    ),
                    activation_function,
                )
            )
            in_channels = channel_size
            in_height = utils.conv_layer_shape_change(
                in_height, kernel_size[i], stride[i], padding[i], 1
            )
            in_width = utils.conv_layer_shape_change(
                in_width, kernel_size[i], stride[i], padding[i], 1
            )
            in_height = in_height // 2
            in_width = in_width // 2
        else:
            layers.append(
                ActivationLayer(
                    torch.nn.Conv2d(
                        in_channels,
                        channel_size,
                        kernel_size=kernel_size[i],
                        stride=stride[i],
                        padding=padding[i],
                        bias=bias,
                        **layer_kwargs,
                    ),
                    activation_function,
                )
            )
            in_channels = channel_size
            in_height = utils.conv_layer_shape_change(
                in_height, kernel_size[i], stride[i], padding[i], 1
            )
            in_width = utils.conv_layer_shape_change(
                in_width, kernel_size[i], stride[i], padding[i], 1
            )
    out_shape = (channel_sizes[-1], in_height, in_width)
    return layers, out_shape
