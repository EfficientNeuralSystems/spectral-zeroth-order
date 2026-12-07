#!/bin/sh
# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
# Redraw every figure into out/ (FIG_OUT=<dir> to write elsewhere) and rewrite tables/tab_learning_rates.tex.
# PYTHON=<interpreter> if python3 is not the one with matplotlib, seaborn, pandas and scipy.
cd "$(dirname "$0")" || exit 1
for f in F*.py tables.py; do
    "${PYTHON:-python3}" "$f" || exit 1
done
