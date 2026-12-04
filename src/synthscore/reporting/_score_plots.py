"""Overview of every score for several models: one row per score, left is closer to the ideal."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from textwrap import wrap

import numpy as np
import pandas as pd

from .._results import SCORES
from ._specs import label, score_span
from ._style import current_style, put_note
from ._theme import FIGURE_DPI, require_matplotlib, style_panel

__all__ = ["plot_score_overview"]

_FAMILY_TITLES = {
    "marginal": "Marginals",
    "joint": "Pairwise association",
    "numeric_grid": "Numeric grid",
    "per_input": "Per-input predictions",
    "copies": "Copies of real rows",
    "rare": "Rare levels",
    "higher_order": "Higher-order structure",
    "joint_tail": "Joint tails",
}
_MIN_WIDTH = 5.0  # inches
_NOTE = (
    "Each dot is a model's distance from the ideal score, as a share of a typical range for that score "
    "(left is better, and the range differs from row to row). A dot on the right edge is at or beyond "
    "that range; the printed value is exact. Grey ticks, when given, are the score of real data against "
    "real data: a finite sample does not reach the ideal, so that is the practical best."
)


def _score_frame(scores) -> pd.DataFrame:
    """Models as rows and full score names as columns, from a frame or a mapping of reports or dicts."""
    if isinstance(scores, pd.DataFrame):
        return scores.astype(float)
    if not isinstance(scores, Mapping) or not scores:
        raise ValueError("scores must be a DataFrame or a non-empty mapping from model name to scores")
    rows = {name: dict(getattr(report, "scores", report)) for name, report in scores.items()}
    return pd.DataFrame.from_dict(rows, orient="index").astype(float)


def _row_scale(name: str, ideal: float, bounds: tuple[float, float], distances: np.ndarray) -> float:
    """The distance from the ideal that fills the row: the library's typical range for the score."""
    span = score_span(name)
    if span > 0:
        return span
    reaches = [abs(bound - ideal) for bound in bounds if np.isfinite(bound)]
    reach = max(reaches, default=0.0)
    if reach > 0:
        return reach
    finite = distances[np.isfinite(distances)]
    return float(finite.max()) if finite.size and finite.max() > 0 else 1.0


def _format(value: float) -> str:
    return "—" if not np.isfinite(value) else f"{value:.3g}"


def plot_score_overview(
    scores,
    *,
    families: Sequence[str] | None = None,
    floor: Mapping[str, float] | pd.Series | None = None,
    figsize: tuple[float, float] | None = None,
):
    """One row per score, one dot per model; each score's closeness to its ideal read left to right.

    ``scores`` is a DataFrame with a row per model and a column per score name (for example
    ``"marginal.num_ks"``), or a mapping from model name to a :func:`synthscore.diagnose` result or to a dict
    of scores. Rows are grouped by score family, in the order the families appear. ``families`` keeps only
    the named families. ``floor`` gives the score of real data against real data for each score name, drawn
    as a grey tick: a finite sample does not reach the ideal, so that is the practical best.

    A score no model could be computed for, and any column that is not a known score, is not drawn and is
    named in the note. Inside ``with paper_style():`` the figure is drawn at page width with short axis
    wording and the note is left to the caption. The note is always stored as ``figure.synthscore_note``.
    Returns a Matplotlib ``Figure``, which is not attached to pyplot.
    """
    _, figure_class = require_matplotlib()
    style = current_style()
    frame = _score_frame(scores)
    unknown = [name for name in frame.columns if name not in SCORES]
    known = [name for name in frame.columns if name in SCORES]
    if families is not None:
        wanted = set(families)
        absent = sorted(wanted - {name.split(".")[0] for name in known})
        if absent:
            have = sorted({name.split(".")[0] for name in known})
            raise ValueError(f"families {absent} have no scores in the table; it has {have}")
        known = [name for name in known if name.split(".")[0] in wanted]
    empty = [name for name in known if not np.isfinite(frame[name].to_numpy(dtype=float)).any()]
    drawn = [name for name in known if name not in empty]
    if not drawn:
        raise ValueError("no scores to plot: none of the columns is a known score with a finite value")
    floor_values = pd.Series(floor, dtype=float) if floor is not None else pd.Series(dtype=float)

    models = list(frame.index)
    palette = style.palette
    colors = {model: palette[index % len(palette)] for index, model in enumerate(models)}
    offsets = {model: (index - (len(models) - 1) / 2) * 0.2 for index, model in enumerate(models)}
    groups: dict[str, list[str]] = {}
    for name in drawn:
        groups.setdefault(name.split(".")[0], []).append(name)

    # one y slot per score, plus one for each family heading
    slots: list[tuple[str, str | None]] = []
    for family, names in groups.items():
        slots.append(("heading", family))
        slots.extend(("score", name) for name in names)
    n = len(slots)

    page = style.name == "paper"
    row_height = 0.2 if page else 0.30
    top_in, bottom_in = (0.45, 0.55) if page else (0.75, 1.35)
    char = 0.55 * style.tick / 72
    wrapped = {name: wrap(label(name), 34) for name in drawn}
    heading_chars = [len(_FAMILY_TITLES.get(f, f.replace("_", " ").title())) * (style.label + 1) / style.tick
                     for f in groups]
    left_in = char * max([len(line) for lines in wrapped.values() for line in lines] + heading_chars) + 0.25
    column_in = (7 if page else 9) * 0.55 * style.small / 72 + 0.2
    if figsize is None:
        width = style.width or (9.0 + 0.9 * len(models))
        figsize = (width, row_height * n + top_in + bottom_in)
    width, height = figsize
    if width < _MIN_WIDTH:
        raise ValueError(
            f"the score overview needs a figure at least {_MIN_WIDTH:g} inches wide to hold its labels, dots "
            f"and value columns; got {width:g}. Use paper_style('text') or paper_style('double'), or draw "
            "fewer "
            "models"
        )
    figure = figure_class(figsize=figsize, dpi=FIGURE_DPI, facecolor=style.figure)
    right_in = column_in * len(models) + 0.1
    axes_width = max(width - left_in - right_in, 1.0)
    axis = figure.add_axes(
        [left_in / width, bottom_in / height, axes_width / width, 1 - (top_in + bottom_in) / height]
    )
    y_of = {slot: n - 1 - i for i, slot in enumerate(slots)}

    labels, tick_y = [], []
    for slot, y in y_of.items():
        kind, name = slot
        if kind == "heading":
            title = _FAMILY_TITLES.get(name, name.replace("_", " ").title())
            axis.text(-0.005, y, title, transform=axis.get_yaxis_transform(), ha="right", va="center",
                      fontsize=style.label + 1, fontweight="bold", color=style.ink)
            continue
        spec = SCORES[name]
        values = frame[name].to_numpy(dtype=float)
        distances = np.abs(values - spec.ideal)
        floor_distance = abs(float(floor_values[name]) - spec.ideal) if name in floor_values.index else np.nan
        scale = _row_scale(name, spec.ideal, spec.bounds, np.append(distances, floor_distance))
        axis.axhline(y - 0.5, color=style.rule, lw=style.hairline, zorder=0, gid="row-separator")
        if np.isfinite(floor_distance):
            at = min(floor_distance / scale, 1.0)
            axis.vlines(at, y - 0.3, y + 0.3, colors=style.muted, linewidth=1.6 if page else 2.0, zorder=1)
        for model, value, distance in zip(models, values, distances, strict=True):
            if not np.isfinite(value):
                continue
            beyond = distance / scale > 1.0
            axis.scatter(
                [min(distance / scale, 1.0)], [y + offsets[model]], s=20 if page else 42,
                marker=">" if beyond else "o", color=colors[model], edgecolors=style.panel, linewidths=0.5,
                zorder=3,
            )
        labels.append("\n".join(wrapped[name]))
        tick_y.append(y)
    axis.set_yticks(tick_y, labels)
    axis.set_ylim(-0.7, n - 0.3)
    axis.set_xlim(-0.04, 1.06)
    axis.set_xticks([0.0, 0.5, 1.0], ["ideal", "half", "range"] if page else
                    ["ideal", "half the typical range", "typical range"])
    axis.set_xlabel(
        "Distance from ideal, share of typical range" if page
        else "Distance from the ideal score, as a share of a typical range for each score",
        fontsize=style.label, color=style.ink, labelpad=3,
    )
    style_panel(axis, left_spine=False, tick_length=0.0, grid_x=True)
    axis.tick_params(axis="y", labelsize=style.tick)

    # the exact values: one column per model, in the model's colour
    step = column_in / axes_width
    for column, model in enumerate(models):
        x = 1.03 + column * step
        axis.text(x, n - 0.45, model, transform=axis.get_yaxis_transform(), ha="left", va="bottom",
                  fontsize=style.label, fontweight="bold", color=colors[model])
        for (kind, name), y in y_of.items():
            if kind == "score":
                value = float(frame.loc[model, name])
                axis.text(x, y, _format(value), transform=axis.get_yaxis_transform(), ha="left", va="center",
                          fontsize=style.small if page else style.note, color=colors[model])

    if len(floor_values):
        from matplotlib.lines import Line2D

        tick = Line2D([], [], color=style.muted, linewidth=1.6, marker="|", markersize=8,
                      label="real data vs real data")
        figure.legend(
            handles=[tick], loc="upper left", bbox_to_anchor=(left_in / width, 1 - 0.12 / height),
            frameon=False, fontsize=style.label,
        )
    notes = [_NOTE]
    if empty:
        names = ", ".join(label(name) for name in empty)
        notes.append(f"Not drawn, because no model has a value: {names}.")
    if unknown:
        notes.append("Not drawn, because they are not known scores: " + ", ".join(map(str, unknown)) + ".")
    put_note(figure, "\n".join(notes))
    return figure
