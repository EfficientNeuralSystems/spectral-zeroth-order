# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Checkpoints: loading weights leaves the random streams alone unless resuming, which restores them."""
import random

import numpy as np
import pytest
import torch

from helpers import batches, net_config, step
from perturbatorch.net import construct_net
from perturbatorch.dist_samplers import NormalDistSampler
from perturbatorch.utils import load_checkpoint, save_checkpoint


@pytest.fixture(autouse=True)
def preserve_rng():
    state = torch.get_rng_state(), np.random.get_state(), random.getstate()
    yield
    torch.set_rng_state(state[0])
    np.random.set_state(state[1])
    random.setstate(state[2])


def _model(**sampler):
    model = torch.nn.Linear(3, 2)
    model.dist_sampler = NormalDistSampler(**{"scale": 0.01, "seed": 42, "num_samples": 2, **sampler})
    return model


def _draws():
    return torch.rand(4), np.random.rand(4), random.random()


def _assert_same_draws(a, b):
    assert torch.equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]


def _adam_step(model, optimizer):
    optimizer.zero_grad()
    model(torch.ones(2, 3)).square().sum().backward()
    optimizer.step()


def test_loading_weights_keeps_the_random_streams(tmp_path):
    model = _model()
    model.dist_sampler.step_count = 7
    save_checkpoint(model, tmp_path / "c.pt", metadata={"epoch": 3})
    restored = _model()
    for seed_all in (torch.manual_seed, np.random.seed, random.seed):
        seed_all(123)
    expected = _draws()
    for seed_all in (torch.manual_seed, np.random.seed, random.seed):
        seed_all(123)
    assert load_checkpoint(restored, tmp_path / "c.pt") == {"epoch": 3}
    _assert_same_draws(_draws(), expected)
    assert restored.dist_sampler.step_count == 0
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters()))
    # The sampler step can be restored on its own, without the global streams.
    restored = _model()
    state = torch.get_rng_state(), np.random.get_state(), random.getstate()
    expected = _draws()
    torch.set_rng_state(state[0])
    np.random.set_state(state[1])
    random.setstate(state[2])
    load_checkpoint(restored, tmp_path / "c.pt", restore_rng=False, sampler=restored.dist_sampler)
    assert restored.dist_sampler.step_count == 7
    _assert_same_draws(_draws(), expected)
    model.dist_sampler.step_count = 5
    load_checkpoint(model, tmp_path / "c.pt")
    assert model.dist_sampler.step_count == 5  # a weights-only load keeps the stream position


def test_resume_restores_the_next_update_exactly(tmp_path):
    model = _model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    _adam_step(model, optimizer)
    model.dist_sampler.step_count = 7
    save_checkpoint(model, tmp_path / "c.pt", optimizer=optimizer)
    expected_draws, expected_noise = _draws(), model.dist_sampler.sample(model.weight, torch.device("cpu"))
    restored = _model()
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=0.1)
    load_checkpoint(restored, tmp_path / "c.pt", optimizer=restored_optimizer, restore_rng=True,
                    sampler=restored.dist_sampler)
    _assert_same_draws(_draws(), expected_draws)
    assert torch.equal(restored.dist_sampler.sample(restored.weight, torch.device("cpu")), expected_noise)
    assert restored.dist_sampler.step_count == 7 and restored_optimizer.param_groups[0]["lr"] == 0.02
    _adam_step(model, optimizer)
    _adam_step(restored, restored_optimizer)  # matching the next update checks the Adam moments
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters()))


def _named_stream_ids(model):
    """The sampler's stream ids keyed by (parameter name, offset)."""
    names = {id(p): name for name, p in model.named_parameters()}
    return {(names[k[0]], k[1]) if isinstance(k, tuple) else (names[k], None): v
            for k, v in model.dist_sampler.param_ids.items()}


def test_resume_restores_extra_noise_streams_of_a_parameter(tmp_path):
    """Per-sample SZO-kappa at even kappa draws dense noise under a (parameter id, offset) key; the
    checkpoint names it, so a resumed model gives the next probes the same stream ids."""
    def model():
        # The 4 -> 16 conv at 4 x 4 has L = 16 <= d / 2 patches: the factored route
        network = dict(type="conv", channel_sizes=[4, 16], hidden_layer_sizes=[], kernel_sizes=3, strides=1,
                       paddings=1, max_pooling=True, bias=True)
        torch.manual_seed(1)
        return construct_net((3, 8, 8), 3, net_config("SZO1", network, batch_mode=True, **{"noise.kappa": 2.0}), "cpu")

    def next_grads(m, x, y):
        for p in m.parameters():
            p.grad = None
        step(m, x, y)
        return [p.grad.clone() for p in m.parameters()]

    (x, y), (x2, y2) = batches("conv", n=2)
    first = model()
    step(first, x, y)
    assert any(isinstance(key, tuple) for key in first.dist_sampler.param_ids)
    save_checkpoint(first, tmp_path / "c.pt")
    second = model()
    # Register the streams in the reverse order first: only the restored state gives them first's ids.
    params = dict(second.named_parameters())
    for name, offset in reversed(list(_named_stream_ids(first))):
        second.dist_sampler.get_param_id(id(params[name]) if offset is None else (id(params[name]), offset))
    assert _named_stream_ids(second) != _named_stream_ids(first)
    load_checkpoint(second, tmp_path / "c.pt", sampler=second.dist_sampler, restore_sampler_state=True)
    assert _named_stream_ids(second) == _named_stream_ids(first)
    for a, b in zip(next_grads(first, x2, y2), next_grads(second, x2, y2)):
        assert torch.equal(a, b)


def test_weights_only_checkpoints_and_device_mapped_cuda_states(tmp_path, monkeypatch):
    model = _model()
    torch.save({"state_dict": model.state_dict()}, tmp_path / "weights_only.pt")  # no resume state
    restored = _model()
    optimizer = torch.optim.Adam(restored.parameters(), lr=0.1)
    restored.dist_sampler.step_count = 5
    rng = torch.get_rng_state()
    assert load_checkpoint(restored, tmp_path / "weights_only.pt", optimizer=optimizer, restore_rng=True,
                           sampler=restored.dist_sampler) == {}
    assert optimizer.param_groups[0]["lr"] == 0.1 and restored.dist_sampler.step_count == 5
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters()))

    byte_state = torch.get_rng_state().clone()

    class DeviceMapped:
        def cpu(self):
            return byte_state

    monkeypatch.setattr(torch, "load", lambda *a, **k: {"state_dict": model.state_dict(),
                                                         "rng_state": {"cuda": [DeviceMapped()]}})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    states = []
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", states.extend)
    load_checkpoint(model, "unused", restore_rng=True)
    assert len(states) == 1 and states[0].device.type == "cpu" and states[0].dtype == torch.uint8
