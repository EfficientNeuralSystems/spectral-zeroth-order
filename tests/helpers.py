# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Shared builders for the tests: small networks, batches and the epoch runner."""

from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

import perturbatorch.utils as utils
import run as runner
from perturbatorch.net import construct_net

ROOT = Path(__file__).resolve().parent.parent
#: The perturbation rules of the paper.
RULES = ["WP", "NP", "NTWP", "SZO1", "SZOINF"]
#: Rules whose layers use the node-space (NP) update, so activation awareness applies.
NODE_RULES = ["NP", "NTWP"]
LOSS = utils.make_loss_func("cce", 0.1)
SHAPES = {"mlp": (6,), "conv": (3, 8, 8)}
NETWORKS = {
    "mlp": dict(type="mlp", hidden_layer_sizes=[8], bias=True),
    # conv -> LeakyReLU, conv -> 2x2 max-pool -> LeakyReLU, readout
    "conv": dict(type="conv", channel_sizes=[4], hidden_layer_sizes=[],
                 kernel_sizes=3, strides=1, paddings=1, max_pooling=True, bias=True),
}


def net_config(rule, network="mlp", K=3, scale=1e-2, **learning):
    """A config for ``construct_net``: a shipped learning yaml with dotted ``learning`` overrides."""
    cfg = OmegaConf.create(dict(seed=42))
    cfg.task = OmegaConf.create(dict(network=NETWORKS[network] if isinstance(network, str) else network))
    cfg.learning = OmegaConf.load(ROOT / f"conf/learning/{rule}.yaml")
    if rule != "BP":
        cfg.learning.noise.num_samples = K
        cfg.learning.noise.scale = scale
    if rule == "SZO1":  # tests exercise the shared-probe SZO-1 unless they ask for the shipped per-example default
        cfg.learning.batch_mode = False
    for key, value in learning.items():
        OmegaConf.update(cfg.learning, key, value, force_add=True)
    return cfg


def build(rule, network="mlp", seed=1, out=3, **kwargs):
    torch.manual_seed(seed)
    shape = SHAPES[network]
    return construct_net(shape[0] if network == "mlp" else shape, out, net_config(rule, network, **kwargs), "cpu")


def batches(network="mlp", n=4, seed=5, size=8, classes=3):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(size, *SHAPES[network], generator=g), torch.randint(0, classes, (size,), generator=g))
            for _ in range(n)]


def step(model, x, y, classes=3, loss=LOSS):
    return model.train_step(x, y, torch.nn.functional.one_hot(y, classes).to(x.dtype), loss)


def model_state(model, optimizer):
    """Weights, buffers, optimizer state and the global RNG, for bitwise comparisons."""
    return ({k: v.clone() for k, v in model.state_dict().items()},
            {(i, k): (v.clone() if torch.is_tensor(v) else v)
             for i, s in enumerate(optimizer.state.values()) for k, v in s.items()},
            torch.get_rng_state().clone())


def assert_same_state(a, b):
    assert a[0].keys() == b[0].keys()
    for name in a[0]:
        assert torch.equal(a[0][name], b[0][name]), name
    assert a[1].keys() == b[1].keys()
    for key in a[1]:
        left, right = a[1][key], b[1][key]
        assert torch.equal(left, right) if torch.is_tensor(left) else left == right, key
    assert torch.equal(a[2], b[2])


# --- the epoch runner (run.train_and_evaluate) on a 9-example synthetic task ---------------------


class _AugmentedDataset(Dataset):
    def __init__(self, shape=(3,)):
        self.x = torch.randn(9, *shape, generator=torch.Generator().manual_seed(17))
        self.y = torch.arange(9) % 2
        self.transform = lambda x: x + .02 * torch.randn_like(x)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.transform(self.x[index]), self.y[index]


def loaders(shape=(3,)):
    train = DataLoader(_AugmentedDataset(shape), batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(19))
    train.clean_transform = lambda x: x
    evaluation = DataLoader(torch.utils.data.TensorDataset(train.dataset.x, train.dataset.y), batch_size=4,
                            generator=torch.Generator().manual_seed(23))
    return train, evaluation


def runner_config(rule="WP", optimizer="adam"):
    """4 epochs, 3 steps each, of a one-hidden-layer MLP (a conv ``task.network`` runs on 3x8x8 inputs)."""
    cfg = OmegaConf.load(ROOT / "conf/config.yaml")
    cfg.task = OmegaConf.create(dict(dataset="synthetic", loss_func=dict(type="CCE", label_smoothing=.1),
                                     network=dict(type="mlp", hidden_layer_sizes=[4], bias=True)))
    cfg.learning = OmegaConf.load(ROOT / f"conf/learning/{rule}.yaml")
    if rule != "BP":
        cfg.learning.noise.num_samples = 3
        cfg.learning.noise.scale = .001
    cfg.optimizer = OmegaConf.load(ROOT / f"conf/optimizer/{optimizer}.yaml")
    cfg.optimizer.fwd_lr = .01
    cfg.scheduler = OmegaConf.load(ROOT / "conf/scheduler/constant.yaml")
    cfg.training.nb_epochs = 4
    cfg.training.num_workers = 0
    cfg.training.save_latest_model = True
    cfg.training.save_best_model = True
    return cfg


def with_training(cfg, **training):
    """A copy of ``cfg`` with ``training.<key>`` overrides."""
    cfg = OmegaConf.create(OmegaConf.to_container(cfg))
    for key, value in training.items():
        OmegaConf.update(cfg, f"training.{key}", value, force_add=True)
    return cfg


def run_training(cfg, directory, device="cpu"):
    """Returns (metrics, latest checkpoint, logger) of a run written to ``directory``."""
    directory.mkdir()
    utils.set_seed(cfg.seed)
    shape = SHAPES["conv"] if cfg.task.network.type == "conv" else (3,)
    train, evaluation = loaders(shape)
    logger = SimpleNamespace(summary={}, run=SimpleNamespace(id="test"), log=lambda *args, **kwargs: None)
    metrics = runner.train_and_evaluate(cfg, device, train, evaluation, shape if len(shape) > 1 else shape[0], 2,
                                        logger, str(directory))
    return metrics, torch.load(directory / "latest_model.pt", weights_only=False), logger


def assert_same_weights(a, b):
    for name, value in a["state_dict"].items():
        assert torch.equal(value, b["state_dict"][name]), name
