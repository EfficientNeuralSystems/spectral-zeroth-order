# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""The learning rules, one module per rule (BP needs no layer code: it trains the plain network;
clipping.py holds the gradient clipping shared by the perturbation rules)."""

from . import base
from . import clipping
from . import wp
from . import szo1
from . import np
from . import ntwp
from . import szoinf

