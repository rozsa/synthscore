"""Plots of rare categorical levels and of joint tail dependence, from the library's detail tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._panels import panel_figure
from ._style import current_style, put_note
from ._theme import require_matplotlib, style_panel

__all__ = ["plot_joint_tails", "plot_rare_levels"]

_RARE_NOTE = (
    "Each point is a categorical level that is rare in the reference table. It sits at its share in the "
    "real table (horizontal) and in the synthetic table (vertical); points on the dotted line match. A "
    "level the synthetic table never produces sits on the line marked 0 on the vertical axis, one the real "
    "table lacks on the line marked 0 on the horizontal axis. Hollow points have fewer than 5 expected "
    "rows in one of the tables, so their shares are noisy. A model that misses rare levels puts them on "
    "the 0 line or below the dotted one."
)
_TAIL_NOTE = (
    "Each point is one numerical pair, direction and quantile: the chance that the second column is beyond "
    "its q-quantile given that the first is beyond its own, in the real table (horizontal) and the "
    "synthetic table (vertical). Points on the dotted line match; points below it mean the synthetic "
    "table has too little joint tail dependence. Thresholds come from the {mode} rule. Cells with too few "
    "conditioning rows are not drawn."
)


def _levels_table(source) -> pd.DataFrame:
    table = source if isinstance(source, pd.DataFrame) else getattr(source, "details", {}).get("rare_levels")
    if table is None:
        raise TypeError("levels must be a DataFrame or a report whose details have a 'rare_levels' table")
    needed = ["column", "level", "p_real", "p_synth", "observation", "low_power"]
    missing = [name for name in needed if name not in table.columns]
    if missing:
        raise ValueError(f"the rare-level table is missing columns {missing}")
    return table


def plot_rare_levels(levels, *, label_worst: int = 3, figsize: tuple[float, float] | None = None):
    """Share of each rare level in the real and the synthetic table, log scale.

    ``levels`` is the ``details["rare_levels"]`` table of :func:`synthscore.metrics.rare_slices.evaluate`,
    or the report that holds it. The ``label_worst`` levels with the largest gap are named on the figure.
    A level with share 0 in one table is placed on a line marked 0, so a missed level is visible and not
    off the log scale.
    """
    _, figure_class = require_matplotlib()
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

    style = current_style()
    table = _levels_table(levels)
    if table.empty:
        raise ValueError("no rare levels to plot: the table has no rows")
    page = style.name == "paper"
    real = table["p_real"].to_numpy(dtype=float)
    synth = table["p_synth"].to_numpy(dtype=float)
    positive = np.concatenate([real[real > 0], synth[synth > 0]])
    if not positive.size:
        raise ValueError("no rare level has a positive share in either table")
    low, high = positive.min(), max(positive.max(), 1e-12)
    floor = low / 3.0
    lo, hi = floor / 1.6, high * 1.6
    x = np.where(real > 0, real, floor)
    y = np.where(synth > 0, synth, floor)

    if figsize is None:  # the paper width, and no taller than a page can use
        figsize = (style.width, min(0.8 * style.width + 0.9, 4.6)) if style.width else (6.5, 6.9)
    figure, (ax,) = panel_figure(figure_class, style, 1, cols=1, figsize=figsize)
    ax.plot([lo, hi], [lo, hi], color=style.muted, lw=0.9, ls=":", zorder=1)
    kinds = [("both_observed", "o", style.palette[0], "in both tables"),
             ("real_only", "v", style.palette[1], "real only"),
             ("synth_only", "^", style.palette[2], "synthetic only")]
    size = 18 if page else 42
    for observation, marker, color, _text in kinds:
        for hollow in (False, True):
            pick = (table["observation"] == observation).to_numpy() & (
                table["low_power"].to_numpy(bool) == hollow
            )
            if pick.any():
                ax.scatter(x[pick], y[pick], s=size, marker=marker, zorder=3, linewidths=0.9,
                           facecolors="none" if hollow else color, edgecolors=color)
    gap = np.abs(np.nan_to_num(synth - real))
    for index in np.argsort(-gap)[: max(label_worst, 0)]:
        if gap[index] <= 0:
            continue
        ax.annotate(f"{table['column'].iloc[index]}={table['level'].iloc[index]}", (x[index], y[index]),
                    xytext=(4, -9 if y[index] <= x[index] else 4), textcoords="offset points",
                    fontsize=style.small, color=style.muted)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ticks = [floor] + [m * 10.0**k for k in range(-9, 1) for m in (1, 2, 5) if floor * 2.0 < m * 10.0**k < hi]
    labels = ["0"] + [f"{100 * t:g}%" for t in ticks[1:]]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FixedFormatter(labels))
        axis.set_minor_locator(NullLocator())
    ax.axhline(floor, color=style.rule, lw=style.hairline, zorder=0)
    ax.axvline(floor, color=style.rule, lw=style.hairline, zorder=0)
    ax.set_xlabel("Share in the real table (log scale)", fontsize=style.label, labelpad=2)
    ax.set_ylabel("Share in the synthetic table (log scale)", fontsize=style.label, labelpad=2)
    ax.set_title("Rare levels", loc="left", fontsize=style.title, fontweight="bold", pad=3 if page else 6)
    style_panel(ax, dark_axes=True, square=not style.width)
    handles = [Line2D([], [], marker=m, color=c, ls="", markersize=4.5 if page else 6, label=text)
               for kind, m, c, text in kinds if (table["observation"] == kind).any()]
    figure.legend(handles=handles, loc="outside upper center", ncol=len(handles), frameon=False,
                  fontsize=style.label)
    put_note(figure, _RARE_NOTE)
    return figure


def plot_joint_tails(pairs, *, mode: str = "reference", figsize: tuple[float, float] | None = None):
    """Joint tail dependence of the real and the synthetic table, one panel per tail side.

    ``pairs`` is the ``details["joint_tail_pairs"]`` table of
    :func:`synthscore.metrics.joint_tails.evaluate`, or the report that holds it. ``mode`` is the threshold
    rule, ``"reference"`` or ``"rank"``; they answer different questions and are never drawn together.
    """
    _, figure_class = require_matplotlib()
    from matplotlib.lines import Line2D

    style = current_style()
    details = getattr(pairs, "details", {})
    table = pairs if isinstance(pairs, pd.DataFrame) else details.get("joint_tail_pairs")
    if table is None:
        raise TypeError("pairs must be a DataFrame or a report whose details have a 'joint_tail_pairs' table")
    if mode not in set(table["threshold_mode"]):
        raise ValueError(f"mode {mode!r} is not in the table; it has {sorted(set(table['threshold_mode']))}")
    usable = table[(table["threshold_mode"] == mode) & (table["status_real"] == "valid")
                   & (table["status_synth"] == "valid")]
    if usable.empty:
        raise ValueError("no pair has enough conditioning rows in both tables to draw")
    sides = [s for s in ("upper", "lower") if (usable["side"] == s).any()]
    quantiles = sorted(usable["quantile"].unique())
    page = style.name == "paper"
    single = len(sides) == 1 and style.width is not None
    if single and figsize is None:  # one panel: the paper width, and no taller than a page can use
        figsize = (style.width, min(0.8 * style.width + 0.9, 4.6))
    figure, axes = panel_figure(figure_class, style, len(sides), max_cols=2, aspect=1.0, figsize=figsize,
                                min_panel=2.4, extra_in=0.25)
    colors = {q: style.palette[i % len(style.palette)] for i, q in enumerate(quantiles)}
    for ax, side in zip(axes, sides, strict=True):
        part = usable[usable["side"] == side]
        ax.plot([0, 1], [0, 1], color=style.muted, lw=0.9, ls=":", zorder=1)
        for q in quantiles:
            cell = part[part["quantile"] == q]
            ax.scatter(cell["lambda_real"], cell["lambda_synth"], s=16 if page else 36, color=colors[q],
                       zorder=3, linewidths=0.4, edgecolors=style.panel)
        ax.text(0.04, 0.96, f"mean |gap| {part['abs_gap'].mean():.3f}", transform=ax.transAxes, ha="left",
                va="top", fontsize=style.small, color=style.muted)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"{side.capitalize()} tail", loc="left", fontsize=style.title, fontweight="bold",
                     pad=3 if page else 6)
        ax.set_xlabel("Real table", fontsize=style.label, labelpad=2)
        ax.set_ylabel("Synthetic table", fontsize=style.label, labelpad=2)
        style_panel(ax, dark_axes=True, square=not single)
    handles = [Line2D([], [], marker="o", color=colors[q], ls="", markersize=4.5 if page else 6,
                      label=f"q = {q:g}") for q in quantiles]
    figure.legend(handles=handles, loc="outside upper center", ncol=len(handles), frameon=False,
                  fontsize=style.label)
    put_note(figure, _TAIL_NOTE.format(mode=mode))
    return figure
