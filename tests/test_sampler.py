# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""The noise sampler: reproducible per-(seed, parameter, step, stream) Gaussian noise.

Keys come from a splitmix64 chain (``derive_stream_seed``). A plain XOR of the parts (``param_id ^ step ^ seed``)
would make run seeds 42 and 43 replay each other's noise with parameters 0 and 1 swapped.
"""
import numpy as np
import pytest
import torch

from perturbatorch.dist_samplers import NormalDistSampler, _finalize_stream_seed, _stream_prefix, derive_stream_seed

CPU = torch.device("cpu")


def _sampler(seed=42, **kwargs):
    return NormalDistSampler(**{"scale": 1.0, "num_samples": 2, "seed": seed, **kwargs})


def _np_mix(x):
    """splitmix64 in numpy (uint64 arithmetic wraps modulo 2**64)."""
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _np_keys(seeds, params, streams, steps):
    s, p, st, t = np.meshgrid(*(np.asarray(v, np.uint64) for v in (seeds, params, streams, steps)), indexing="ij")
    return _np_mix(_np_mix(_np_mix(_np_mix(s) ^ p) ^ st) ^ t)


def test_same_seed_and_step_give_the_same_noise_and_steps_advance():
    w = torch.zeros(4, 6)
    a, b = _sampler(7), _sampler(7)
    previous = None
    for _ in range(3):
        x, y = a.sample(w, CPU), b.sample(w, CPU)
        assert torch.equal(x, y)
        assert previous is None or not torch.equal(x, previous)
        previous = x
        a.step()
        b.step()
    assert not torch.equal(_sampler(42).sample(w, CPU), _sampler(43).sample(w, CPU))


def test_noise_keys_match_the_splitmix64_reference_and_do_not_collide():
    rng = np.random.default_rng(0)
    for seed, param, stream, step in rng.integers(0, 10**6, size=(50, 4)):
        expected = _np_keys([seed], [param], [stream], [step]).item()
        assert derive_stream_seed(int(seed), int(param), int(step), int(stream)) == expected
        assert _finalize_stream_seed(_stream_prefix(int(seed), int(param), int(stream)), int(step)) == expected
    keys = _np_keys(range(101), range(20), range(2), range(1000)).ravel()
    assert np.unique(keys).size == keys.size
    # key = mix(prefix ^ step) with mix a bijection, so for steps < 2**17 two keys can only collide when
    # two prefixes agree on their top 47 bits: none do for seeds 0..100 x 20 params x 2 streams.
    prefixes = [_stream_prefix(s, p, st) for s in range(101) for p in range(20) for st in range(2)]
    assert len({p >> 17 for p in prefixes}) == len(prefixes)
    for args in [(0, 0, 0), (2**63, 7, 3), (-1, 1, 1), (42, 10**6, 10**9)]:
        assert 0 <= derive_stream_seed(*args) < 2**64
        torch.Generator().manual_seed(derive_stream_seed(*args))


def test_nearby_seeds_do_not_share_parameter_streams():
    w0, w1 = torch.zeros(5, 7), torch.zeros(5, 7)
    a, b = _sampler(42), _sampler(43)
    for sampler in (a, b):
        sampler.get_param_id(w0)
        sampler.get_param_id(w1)
    for _ in range(5):
        for x in [a.sample(w, CPU) for w in (w0, w1)]:
            for y in [b.sample(w, CPU) for w in (w0, w1)]:
                assert not torch.equal(x, y)
        a.step()
        b.step()


def test_extra_streams_of_a_parameter_get_their_own_ids():
    """A (parameter id, offset) key is a separate stream, registered in order like a parameter."""
    s, w = _sampler(), torch.zeros(3, 2)
    first = s.sample(w, CPU)
    extra = s.sample(w, CPU, key=(id(w), 1))
    assert list(s.param_ids.values()) == [0, 1] and (id(w), 1) in s.param_ids
    assert not torch.equal(first, extra) and torch.equal(extra, s.sample(w, CPU, key=(id(w), 1)))


def test_noise_dtype_and_shape():
    for dtype in (torch.float16, torch.float32, torch.float64):
        p = torch.nn.Parameter(torch.ones(4, 3, dtype=dtype))
        sample = _sampler(num_samples=3).sample(p, p.device, batch_size=2)
        assert sample.shape == (3, 2, 4, 3) and torch.isfinite(sample).all()
        assert sample.dtype == torch.promote_types(dtype, torch.float32)


def test_invalid_sampler_settings_are_refused():
    for count in (0, -1, 1.5, None, True):
        with pytest.raises(ValueError, match="positive integer"):
            NormalDistSampler(scale=0.01, num_samples=count)
    with pytest.raises(ValueError, match="batch_size"):
        _sampler().sample(torch.zeros(4), CPU, batch_size=0)
