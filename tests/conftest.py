# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Shared pytest fixtures."""

import pytest
import torch


@pytest.fixture(autouse=True)
def fp32_default():
    """Every test starts in float32; a test may switch the default dtype, it is reset afterwards."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(previous)
