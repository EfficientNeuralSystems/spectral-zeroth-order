# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Plot style and method colours/order for the gradient-alignment notebook (notebooks/gradient_alignment.ipynb)."""
import shutil
import warnings

import matplotlib as mpl
import pandas as pd
import seaborn as sns

# Method colour mapping for consistent visualization
METHOD_COLORS = {
    "bp": "#000000",
    "wp": "#313e90",
    "np": "#be473e",
    "ntwp": "#f5b877",
    "szo1": "#5d9fef",
    "szoinf": "#afe6b2",
}

# Display names (paper names); methods may be given in either form
METHOD_DISPLAY_NAMES = {
    "bp": "BP",
    "wp": "WP",
    "np": "NP",
    "ntwp": "NTWP",
    "szo1": "SZO-1",
    "szoinf": "SZO-∞",
}

# Preferred order for consistent legends
METHOD_ORDER = [
    "bp",
    "wp",
    "np",
    "ntwp",
    "szo1",
    "szoinf",
]


def _internal_name(method) -> str:
    """Lower-case internal name of a method given by internal or display name."""
    display_to_lower = {v.lower(): k for k, v in METHOD_DISPLAY_NAMES.items()}
    return display_to_lower.get(str(method).lower(), str(method).lower())


def latex_available() -> bool:
    """
    Check whether a usable LaTeX setup is available for matplotlib text rendering.
    """
    tex = shutil.which("latex")
    dvipng = shutil.which("dvipng")
    return bool(tex and dvipng)


def get_plot_rc(font_scale: float = 1.0, use_latex: bool | None = None) -> dict:
    """
    Build matplotlib rcParams for consistent plot styling.

    Parameters
    ----------
    font_scale:
        Global scale factor for font sizes.

    use_latex:
        If True, force LaTeX rendering.
        If False, disable LaTeX rendering.
        If None, enable LaTeX only if available.
    """
    rc = {
        # ---------------------------------------------------------------------
        # Line & Marker defaults
        # ---------------------------------------------------------------------
        "lines.linewidth":       2.0,
        "lines.markersize":      5,

        # ---------------------------------------------------------------------
        # Figure & Font sizes
        # ---------------------------------------------------------------------
        "figure.titlesize":      10 * font_scale,
        "axes.titlesize":        10 * font_scale,
        "axes.labelsize":        10 * font_scale,
        "font.size":             10 * font_scale,
        "legend.fontsize":       10 * font_scale,
        "legend.title_fontsize": 10 * font_scale,

        # ---------------------------------------------------------------------
        # Tick Label sizes
        # ---------------------------------------------------------------------
        "xtick.labelsize":       8 * font_scale,
        "ytick.labelsize":       8 * font_scale,

        # ---------------------------------------------------------------------
        # Weights
        # ---------------------------------------------------------------------
        "figure.titleweight":    "normal",
        "axes.titleweight":      "normal",
        "axes.labelweight":      "normal",

        # ---------------------------------------------------------------------
        # Unicode minus sign
        # ---------------------------------------------------------------------
        "axes.unicode_minus":    True,

        # ---------------------------------------------------------------------
        # Grid & tick colors
        # ---------------------------------------------------------------------
        "grid.color":            "#cccccc",
        "grid.linestyle":        "-",
        "grid.linewidth":        0.5,

        "axes.edgecolor":        "#cccccc",

        "xtick.color":           "#cccccc",
        "ytick.color":           "#cccccc",

        "xtick.labelcolor":      "black",
        "ytick.labelcolor":      "black",

        # ---------------------------------------------------------------------
        # Major tick visibility & appearance
        # ---------------------------------------------------------------------
        "xtick.bottom":          True,
        "ytick.left":            True,
        "xtick.top":             False,
        "ytick.right":           False,

        "xtick.major.size":      4,
        "ytick.major.size":      4,
        "xtick.major.width":     1.0,
        "ytick.major.width":     1.0,

        # ---------------------------------------------------------------------
        # Minor ticks
        # ---------------------------------------------------------------------
        "xtick.minor.visible":   False,
        "ytick.minor.visible":   False,

        # ---------------------------------------------------------------------
        # Save & display DPI
        # ---------------------------------------------------------------------
        "figure.dpi":            300,
        "savefig.dpi":           300,

        # ---------------------------------------------------------------------
        # Legend defaults
        # ---------------------------------------------------------------------
        "legend.frameon":        False,
        "legend.loc":            "upper center",

        # ---------------------------------------------------------------------
        # Spacing
        # ---------------------------------------------------------------------
        "axes.titlepad":         6.0,
        "axes.labelpad":         4.0,
        "legend.handlelength":   2.0,
        "legend.handletextpad":  0.6,
        "legend.columnspacing":  1.2,
        "legend.borderaxespad":  0.6,
    }

    if use_latex is None:
        use_latex = latex_available()

    if use_latex:
        rc.update({
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{amsmath, amssymb, cmbright}",
        })
    else:
        rc.update({
            "text.usetex": False,
        })

    return rc


def set_plot_style(
        font_scale: float = 1.0,
        use_latex: bool | None = None,
        ignore_palette_warnings: bool = True,
    ) -> dict:
    """
    Apply standardized matplotlib/seaborn plot styling.

    Returns
    -------
    dict
        The rcParams dictionary that was applied.
    """
    rc = get_plot_rc(font_scale=font_scale, use_latex=use_latex)

    mpl.rcParams.update(rc)
    sns.set_context("paper", font_scale=font_scale, rc=rc)
    sns.set_style("whitegrid", rc=rc)

    if ignore_palette_warnings:
        warnings.filterwarnings(
            "ignore",
            message="The palette list has more values",
        )

    return rc


def get_ordered_methods(methods, method_order=METHOD_ORDER):
    """
    Return methods in preferred order, preserving original casing from `methods`.
    Unknown methods are appended at the end in their original order.

    Example:
        ["BP", "NP", "WP"] -> ["BP", "WP", "NP"]
    """
    methods = list(pd.Series(methods).dropna().unique())
    lower_to_original = {_internal_name(m): m for m in methods}
    ordered_known = [lower_to_original[m] for m in method_order if m in lower_to_original]
    ordered_unknown = [m for m in methods if _internal_name(m) not in method_order]
    return ordered_known + ordered_unknown


def get_method_palette(methods, palette=METHOD_COLORS, fallback="#333333"):
    """
    Return a seaborn-compatible palette dict for the provided methods.
    Preserves original method names as keys.
    """
    return {method: palette.get(_internal_name(method), fallback) for method in methods}
