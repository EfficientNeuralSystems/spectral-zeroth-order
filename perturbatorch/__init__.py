# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""perturbatorch: perturbation-based learning rules (NP, WP, NTWP, SZO-kappa, SZO-inf) as drop-in
replacements for torch.nn.Linear and torch.nn.Conv2d, with backpropagation (BP) as the reference."""

from . import learning
from . import net
from . import utils
from . import conversion
from . import optimizers
from . import dist_samplers
from . import activation
from . import plotting

__version__ = "1.0.0"
