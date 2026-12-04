"""Standalone marginal comparisons: empirical CDFs of numerical columns, level shares of categorical ones."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .._stats import ks_distance
from ..schema import TableSchema
from ._panels import panel_figure
from ._style import current_style, put_note
from ._theme import require_matplotlib, style_panel

__all__ = ["plot_category_shares", "plot_ecdf_comparison"]

_ECDF_NOTE = (
    "Each curve is the share of rows at or below a value. The black curve is the real table. The largest "
    "vertical gap between a model's curve and the real one is its KS statistic, marked when there is one "
    "model. Missing values are left out of both curves."
)
_SHARES_NOTE = (
    "Bars are the share of rows at each level. TVD is half the sum of the absolute share gaps over every "
    "level, so it is also the share of rows that would have to move to make the two match. The levels "
    "after the first {top} by real share are pooled as 'other'."
)


def _models(synth) -> dict[str, pd.DataFrame]:
    if isinstance(synth, pd.DataFrame):
        return {"synthetic": synth}
    if isinstance(synth, Mapping) and synth:
        return {str(name): table for name, table in synth.items()}
    raise ValueError("synth must be a DataFrame or a non-empty mapping from model name to DataFrame")


def _pick(schema_columns: Sequence[str], columns, kind: str) -> list[str]:
    if columns is None:
        return list(schema_columns)
    unknown = [name for name in columns if name not in schema_columns]
    if unknown:
        have = list(schema_columns)
        raise ValueError(f"columns {unknown} are not {kind} columns of the schema; they are {have}")
    return list(columns)


def _key(figure, style, handles) -> None:
    figure.legend(handles=handles, loc="outside upper center", ncol=len(handles), frameon=False,
                  fontsize=style.label)


def plot_ecdf_comparison(
    real: pd.DataFrame,
    synth,
    schema: TableSchema,
    *,
    columns: Sequence[str] | None = None,
    max_columns: int = 12,
    figsize: tuple[float, float] | None = None,
):
    """Empirical CDF of the real table and of each synthetic table, one panel per numerical column.

    ``synth`` is one DataFrame or a mapping from model name to DataFrame. ``columns`` picks numerical
    columns of ``schema`` (default: the first ``max_columns`` of them; the rest are named in the note). With
    one model the largest gap, the KS statistic, is drawn and printed on each panel; with several the
    statistics are in the key of the first panel.
    """
    _, figure_class = require_matplotlib()
    from matplotlib.lines import Line2D

    style = current_style()
    models = _models(synth)
    names = _pick(schema.numerical, columns, "numerical")
    if not names:
        raise ValueError("the schema has no numerical columns to plot")
    omitted = names[max_columns:]
    names = names[:max_columns]
    real_table = schema.prepare(real, name="real")
    tables = {model: schema.prepare(table, name=model) for model, table in models.items()}
    colors = {model: style.palette[i % len(style.palette)] for i, model in enumerate(models)}
    page = style.name == "paper"

    figure, axes = panel_figure(figure_class, style, len(names), aspect=0.75, figsize=figsize,
                                min_panel=1.5, extra_in=0.3)
    unscored = []
    for ax, name in zip(axes, names, strict=True):
        observed = real_table[name].to_numpy(dtype=float)
        observed = observed[np.isfinite(observed)]
        if not observed.size:
            unscored.append(name)
            ax.set_visible(False)
            continue
        arrays = {m: t[name].to_numpy(dtype=float) for m, t in tables.items()}
        arrays = {m: a[np.isfinite(a)] for m, a in arrays.items()}
        pooled = np.concatenate([observed, *arrays.values()])
        grid = np.unique(np.quantile(pooled, np.linspace(0, 1, 400)))
        sorted_real = np.sort(observed)
        real_cdf = np.searchsorted(sorted_real, grid, side="right") / observed.size
        ax.plot(grid, real_cdf, color=style.ink, lw=1.1 if page else 1.6, zorder=3)
        gaps = {}
        for model, values in arrays.items():
            if not values.size:
                continue
            cdf = np.searchsorted(np.sort(values), grid, side="right") / values.size
            ax.plot(grid, cdf, color=colors[model], lw=1.0 if page else 1.5, zorder=4)
            gaps[model] = ks_distance(observed, values)
            if len(models) == 1:
                at = int(np.argmax(np.abs(cdf - real_cdf)))
                ax.vlines(grid[at], real_cdf[at], cdf[at], color=style.muted, lw=0.8, ls=":", zorder=5)
        if len(gaps) == 1:
            ax.text(0.97, 0.06, f"KS {next(iter(gaps.values())):.3f}", transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=style.small, color=style.muted)
        ax.set_title(name, loc="left", fontsize=style.title, fontweight="bold", pad=3 if page else 6)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Value", fontsize=style.label, labelpad=2)
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel("Share of rows at or below", fontsize=style.label, labelpad=2)
        style_panel(ax, dark_axes=True)
    handles = [Line2D([], [], color=style.ink, lw=1.4, label="real")]
    handles += [Line2D([], [], color=colors[m], lw=1.4, label=m) for m in models]
    _key(figure, style, handles)
    notes = [_ECDF_NOTE]
    if omitted:
        notes.append(f"Not drawn, because of max_columns={max_columns}: {', '.join(omitted)}.")
    if unscored:
        notes.append(f"Not drawn, because the real column has no values: {', '.join(unscored)}.")
    put_note(figure, "\n".join(notes))
    return figure


def plot_category_shares(
    real: pd.DataFrame,
    synth,
    schema: TableSchema,
    *,
    columns: Sequence[str] | None = None,
    top: int = 8,
    max_columns: int = 12,
    figsize: tuple[float, float] | None = None,
):
    """Share of rows at each level in the real table and in each synthetic table, per categorical column.

    ``synth`` is one DataFrame or a mapping from model name to DataFrame. The ``top`` levels by real share
    are drawn and the rest pooled as ``other``, which keeps a column with many levels readable; the TVD
    printed on each panel uses every level. Levels a table lacks have share 0. ``columns`` picks categorical
    columns of ``schema`` (default: the first ``max_columns``).
    """
    _, figure_class = require_matplotlib()
    from matplotlib.patches import Patch

    if top < 1:
        raise ValueError("top must be at least 1")
    style = current_style()
    models = _models(synth)
    names = _pick(schema.categorical, columns, "categorical")
    if not names:
        raise ValueError("the schema has no categorical columns to plot")
    omitted = names[max_columns:]
    names = names[:max_columns]
    real_table = schema.prepare(real, name="real")
    tables = {model: schema.prepare(table, name=model) for model, table in models.items()}
    colors = {model: style.palette[i % len(style.palette)] for i, model in enumerate(models)}
    real_color = "#8C8C8C" if style.name == "paper" else style.muted
    page = style.name == "paper"
    series = ["real", *models]
    height_each = 0.8 / len(series)

    figure, axes = panel_figure(figure_class, style, len(names), aspect=0.8, figsize=figsize,
                                min_panel=2.2, extra_in=0.3)
    for ax, name in zip(axes, names, strict=True):
        shares = {"real": real_table[name].value_counts(normalize=True)}
        for model, table in tables.items():
            shares[model] = table[name].value_counts(normalize=True)
        levels = list(shares["real"].index)
        extra = [lvl for s in shares.values() for lvl in s.index if lvl not in levels]
        levels += list(dict.fromkeys(extra))
        frame = pd.DataFrame({k: s.reindex(levels).fillna(0.0) for k, s in shares.items()})
        tvd = {m: 0.5 * float(np.abs(frame["real"] - frame[m]).sum()) for m in models}
        shown = frame.iloc[:top].copy()
        rest = frame.iloc[top:]
        labels = [str(level) for level in shown.index]
        if len(rest):
            shown.loc["other"] = rest.sum()
            labels.append(f"other ({len(rest)})")
        for k, key in enumerate(series):
            y = np.arange(len(shown)) + (k - (len(series) - 1) / 2) * height_each
            ax.barh(y, shown[key].to_numpy(), height=height_each * 0.92,
                    color=real_color if key == "real" else colors[key], zorder=2)
        ax.set_yticks(range(len(shown)), labels, fontsize=style.tick)
        ax.invert_yaxis()
        ax.set_xlim(left=0)
        ax.set_title(name, loc="left", fontsize=style.title, fontweight="bold", pad=3 if page else 6)
        ax.set_xlabel("Share of rows", fontsize=style.label, labelpad=2)
        ax.set_ylabel("Level", fontsize=style.label, labelpad=2)
        ax.text(1.0, 1.02, "TVD " + ", ".join(f"{v:.3f}" for v in tvd.values()), transform=ax.transAxes,
                ha="right", va="bottom", fontsize=style.small, color=style.muted)
        style_panel(ax, dark_axes=True, grid_x=True)
    handles = [Patch(color=real_color, label="real")] + [Patch(color=colors[m], label=m) for m in models]
    _key(figure, style, handles)
    notes = [_SHARES_NOTE.format(top=top)]
    if omitted:
        notes.append(f"Not drawn, because of max_columns={max_columns}: {', '.join(omitted)}.")
    put_note(figure, "\n".join(notes))
    return figure
