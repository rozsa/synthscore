"""Rank histograms of the per-input draws: do the observed values look like one more draw?"""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil
from statistics import NormalDist

import numpy as np
import pandas as pd

from ..metrics.per_input import _by_input, _prepare, _validate_draws
from ..schema import TableSchema
from ._panels import choose_columns
from ._style import current_style, put_note
from ._theme import FIGURE_DPI, require_matplotlib, style_panel

__all__ = ["plot_rank_histograms"]

_READING = (
    "Each bar is the share of observed values whose rank among their own input's draws falls in that tenth "
    "of [0, 1]. If the draws and the observed values come from one distribution, every bar is near the "
    "dashed line. Tall bars at both ends: the draws are too narrow. A hump in the middle: too wide. "
    "A slope: the draws sit too high or too low. The band is a pointwise {level:g}% range for one bar, "
    "assuming independent inputs."
)


def _rank_shares(outcomes: dict, draws: dict, bins: int) -> tuple[np.ndarray, int]:
    """Mean share of rank mass in each of ``bins`` equal bins of [0, 1], and the number of inputs scored.

    The rank of an observed value among ``m`` draws is spread uniformly over ``[lo, hi]``, with ``lo`` and
    ``hi`` counting the draws below and at or below it, so ties and the discreteness of the ranks are
    integrated out rather than jittered. This is the rank mass behind ``per_input_calibration``. Each
    input's outcomes are averaged first and inputs are weighted equally, as there.
    """
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = np.zeros(bins)
    scored = 0
    for key, observed in outcomes.items():
        ordered = np.sort(draws[key])
        if not observed.size or ordered.size < 2:
            continue
        lo = np.searchsorted(ordered, observed, side="left") / (ordered.size + 1)
        hi = (np.searchsorted(ordered, observed, side="right") + 1) / (ordered.size + 1)
        top = np.minimum(hi[:, None], edges[None, 1:])
        bottom = np.maximum(lo[:, None], edges[None, :-1])
        overlap = np.clip(top - bottom, 0, None)
        total += (overlap / (hi - lo)[:, None]).mean(axis=0)
        scored += 1
    return (total / scored if scored else np.full(bins, np.nan)), scored


def plot_rank_histograms(
    target: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    columns: Sequence[str] | None = None,
    bins: int = 10,
    confidence: float = 0.95,
    figsize: tuple[float, float] | None = None,
):
    """Rank histogram of the observed values among each input's draws, one panel per numerical column.

    ``target`` and ``synth`` are laid out as for :func:`synthscore.per_input.evaluate`: indexed by input
    label, with the same number of draws, at least two, for every input. The figure shows where the observed
    values fall among their own input's draws. A flat histogram means they look like one more draw. The
    bottom and top fifths printed on each panel are the rates in ``per_input_calibration``, which is the
    value 0.2 for a calibrated generator.

    ``columns`` picks numerical columns of ``schema`` (default: all of them that can be scored). A column
    with no input that has an observed value and two draws is named in the footer, not dropped silently.
    ``bins`` must divide the unit interval so that the fifths line up with bin edges, so it is a multiple of
    five. The band is a pointwise range for one bar assuming independent inputs, not a test. Inside
    ``with paper_style():`` the figure is drawn at page width with the note left to the caption, which is
    always stored as ``figure.synthscore_note``. Returns a Matplotlib ``Figure``, which is not attached to
    pyplot.
    """
    _, figure_class = require_matplotlib()
    if bins < 5 or bins % 5:
        raise ValueError("bins must be a multiple of 5, so the bottom and top fifths line up with bin edges")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    truth = _prepare(target, schema, "target")
    draws = _prepare(synth, schema, "synth")
    _validate_draws(truth, draws)
    available = list(schema.numerical)
    if columns is None:
        columns = available
    else:
        unknown = [name for name in columns if name not in available]
        if unknown:
            raise ValueError(
                f"columns {unknown} are not numerical columns of the schema; they are {available}"
            )
    if not columns:
        raise ValueError("the schema has no numerical columns to plot")

    panels, unscored = [], []
    for name in columns:
        shares, scored = _rank_shares(_by_input(truth[name]), _by_input(draws[name]), bins)
        (panels if scored else unscored).append((name, shares, scored))
    if not panels:
        raise ValueError("no column has an input with an observed value and at least two draws")

    style = current_style()
    page = style.name == "paper"
    width = figsize[0] if figsize else (style.width or 3.6 * min(3, len(panels)) + 0.6)
    # panels per row: as many as leave each at least 1.45 inches wide on a page, 3.2 on a screen
    ncols = choose_columns(len(panels), min(3, int(width / (1.45 if page else 3.2))))
    nrows = ceil(len(panels) / ncols)
    left_in, right_in = (0.5, 0.1) if page else (0.55, 0.15)
    panel_in = (width - left_in - right_in) / ncols
    row_in = (0.72 if page else 0.8) * panel_in + (0.45 if page else 0.7)  # a panel and its title and label
    top_in, bottom_in = (0.3, 0.5) if page else (0.5, 1.15)
    if figsize is None:
        figsize = (width, top_in + bottom_in + row_in * nrows)
    figure = figure_class(figsize=figsize, dpi=FIGURE_DPI, facecolor=style.figure)
    grid = figure.add_gridspec(
        nrows, ncols, left=left_in / figsize[0], right=1 - right_in / figsize[0], top=1 - top_in / figsize[1],
        bottom=bottom_in / figsize[1], hspace=0.62 if page else 0.55, wspace=0.32 if page else 0.25,
    )
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    expected = 1.0 / bins
    centers = (np.arange(bins) + 0.5) / bins
    for index, (name, shares, scored) in enumerate(panels):
        ax = figure.add_subplot(grid[index // ncols, index % ncols])
        half = z * np.sqrt(expected * (1 - expected) / scored)
        ax.axhspan(max(expected - half, 0.0), expected + half, color=style.rule, alpha=0.6, lw=0, zorder=0)
        ax.bar(centers, shares, width=0.92 / bins, color=style.palette[0], zorder=2)
        ax.axhline(expected, color=style.muted, ls="--", lw=0.9 if page else 1.1, zorder=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, max(float(np.nanmax(shares)), expected + half) * (1.4 if panel_in < 2.4 else 1.22))
        ax.set_title(str(name), loc="left", fontsize=style.title, fontweight="bold", pad=3 if page else 6)
        fifth = bins // 5
        low, high = float(shares[:fifth].sum()), float(shares[-fifth:].sum())
        if not page:
            text = f"below 20%: {low:.2f}   above 80%: {high:.2f}   (0.20 each if calibrated)"
        elif panel_in < 2.4:  # a narrow panel: one rate per line
            text = f"bottom fifth {low:.2f}\ntop fifth {high:.2f}"
        else:
            text = f"bottom fifth {low:.2f}, top fifth {high:.2f}"
        ax.text(0.02, 0.97, text, transform=ax.transAxes, ha="left", va="top", fontsize=style.small,
                color=style.muted)
        if index % ncols == 0:
            ax.set_ylabel("Share of observed values", fontsize=style.label, color=style.ink, labelpad=2)
        ax.set_xlabel("Rank among the draws", fontsize=style.label, color=style.ink, labelpad=2)
        style_panel(ax, dark_axes=True)
    notes = [_READING.format(level=100 * confidence)]
    if unscored:
        names = ", ".join(str(name) for name, _, _ in unscored)
        notes.append(f"Not drawn, because no input has an observed value and two draws: {names}.")
    put_note(figure, "\n".join(notes), width=150)
    return figure
