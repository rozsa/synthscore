"""Association heatmaps: where the synthetic table's pairwise dependence differs from the real one."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._panels import panel_figure
from ._style import current_style, put_note
from ._theme import require_matplotlib, style_panel

__all__ = ["plot_association_heatmaps"]

_NOTE = (
    "Each cell is the association of a column pair: Spearman correlation for two numerical columns, "
    "bias-corrected Cramér's V for two categorical columns, and the bias-adjusted correlation ratio for a "
    "numerical and a categorical column. The three are on different scales, so compare cells of one kind. "
    "The real and synthetic panels show the absolute value; the right panel is synthetic minus real, with "
    "the sign kept for Spearman, so a lost or reversed dependence shows as a strong cell."
)


def _pair_table(source) -> pd.DataFrame:
    """The per-pair table: a frame of pairs, or a report of ``joint.evaluate`` / ``diagnose``."""
    table = source
    if not isinstance(source, pd.DataFrame):
        details = getattr(source, "details", None)
        if not isinstance(details, dict) or "pairs" not in details:
            raise TypeError("pairs must be a DataFrame or a report whose details have a 'pairs' table")
        table = details["pairs"]
    missing = [name for name in ("a", "b", "real", "synth", "kind") if name not in table.columns]
    if missing:
        raise ValueError(f"the pair table is missing columns {missing}")
    return table


def _matrices(table: pd.DataFrame, names: list[str]):
    index = {name: i for i, name in enumerate(names)}
    shape = (len(names), len(names))
    real, synth = np.full(shape, np.nan), np.full(shape, np.nan)
    signed = np.full(shape, np.nan)
    for row in table.itertuples():
        if row.a not in index or row.b not in index:
            continue
        i, j = index[row.a], index[row.b]
        real[i, j] = real[j, i] = abs(row.real)
        synth[i, j] = synth[j, i] = abs(row.synth)
        signed[i, j] = signed[j, i] = row.synth - row.real
    return real, synth, signed


def plot_association_heatmaps(
    pairs,
    *,
    columns: list[str] | None = None,
    annotate: bool | None = None,
    figsize: tuple[float, float] | None = None,
):
    """Heatmaps of pairwise association in the real and synthetic tables, and of their difference.

    ``pairs`` is the ``details["pairs"]`` table of :func:`synthscore.metrics.joint.evaluate` (also the
    ``pairs`` table of a :func:`synthscore.diagnose` result), or the report that holds it. ``columns`` fixes
    the order and the subset of columns; the default is the order of first appearance. Cells are annotated
    with their value when there are at most 12 columns, unless ``annotate`` says otherwise. Pairs the table
    does not have, such as a column with itself, are left blank. The figure holds the three panels side by
    side, or stacked in a figure narrower than 5 inches. Returns a Matplotlib ``Figure``, which is not
    attached to pyplot.
    """
    _, figure_class = require_matplotlib()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    style = current_style()
    table = _pair_table(pairs)
    if table.empty:
        raise ValueError("the pair table has no rows to plot")
    names = list(columns) if columns is not None else list(dict.fromkeys([*table["a"], *table["b"]]))
    if len(names) < 2:
        raise ValueError("at least two columns are needed")
    unknown = [name for name in names if name not in set(table["a"]) | set(table["b"])]
    if unknown:
        raise ValueError(f"columns {unknown} do not appear in the pair table")
    real, synth, signed = _matrices(table, names)
    annotate = len(names) <= 12 if annotate is None else annotate

    page = style.name == "paper"
    width = figsize[0] if figsize else (style.width or 11.5)
    figure, axes = panel_figure(
        figure_class, style, 3, cols=3 if width >= 5.0 else 1, aspect=1.0, figsize=figsize,
        screen_panel=3.6, min_panel=1.7, extra_in=0.35,
    )
    sequential = LinearSegmentedColormap.from_list("ss_seq", ["#FFFFFF", style.palette[0]])
    diverging = LinearSegmentedColormap.from_list("ss_div", [style.palette[1], "#FFFFFF", style.palette[0]])
    limit = max(float(np.nanmax(np.abs(signed))) if np.isfinite(signed).any() else 0.0, 0.1)
    panels = [
        ("Real", real, sequential, dict(vmin=0.0, vmax=1.0), "absolute association"),
        ("Synthetic", synth, sequential, dict(vmin=0.0, vmax=1.0), "absolute association"),
        ("Synthetic \u2212 real", signed, diverging, dict(norm=TwoSlopeNorm(0.0, -limit, limit)),
         "difference"),
    ]
    size = style.small if page else style.tick
    for ax, (title, matrix, cmap, scale, bar_label) in zip(axes, panels, strict=True):
        shown = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, aspect="equal", interpolation="nearest",
                          **scale)
        ax.set_title(title, loc="left", fontsize=style.title, fontweight="bold", pad=3 if page else 6)
        if len(names) <= 30:
            ax.set_xticks(range(len(names)), names, rotation=60 if len(names) > 6 else 0,
                          ha="right" if len(names) > 6 else "center", fontsize=size)
            ax.set_yticks(range(len(names)), names, fontsize=size)
        else:
            ax.set_xticks([])
            ax.set_yticks([])
        style_panel(ax, left_spine=False, tick_length=2.0, dark_axes=True)
        for side in ax.spines.values():
            side.set_visible(False)
        if annotate:
            for i in range(len(names)):
                for j in range(len(names)):
                    if np.isfinite(matrix[i, j]):
                        level = abs(matrix[i, j]) / (limit if bar_label == "difference" else 1.0)
                        ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=style.small,
                                color="#FFFFFF" if level > 0.6 else style.ink)
        bar = figure.colorbar(shown, ax=ax, shrink=0.8, pad=0.03, aspect=18)
        bar.ax.tick_params(labelsize=size, length=2)
        bar.outline.set_visible(False)
        bar.set_label(bar_label, fontsize=size)
    notes = [_NOTE]
    flagged = int(table.get("synth_undefined", pd.Series(False, index=table.index)).sum())
    if flagged:
        notes.append(f"{flagged} pairs have no synthetic association; it counts as 0 in those cells.")
    put_note(figure, "\n".join(notes))
    return figure
