"""Figure of a :func:`synthscore.per_input.compare` table: each model's score and their paired difference."""

from __future__ import annotations

from collections.abc import Sequence
from textwrap import wrap

import numpy as np
import pandas as pd

from ._style import Style, current_style, put_note
from ._theme import FIGURE_DPI, require_matplotlib, style_panel

__all__ = ["plot_paired_deltas"]

#: Scores for which a negative difference (candidate minus baseline) favours the candidate.
_LOWER_IS_BETTER = ("crps", "brier", "energy", "variogram")
_TITLES = {
    "crps": "CRPS, numerical columns",
    "brier": "Brier score, categorical columns",
    "energy": "Energy score, jointly generated numerical columns",
    "variogram": "Variogram score, jointly generated numerical columns",
    "tail_excess": "Tail excess (signed shift, zero is the target)",
    "tail_imbalance": "Tail imbalance (signed shift, zero is the target)",
}
#: What each score is measured in, for the axis label. Scores are as returned by ``per_input.compare``.
_UNITS = {
    "crps": "CRPS, in training standard deviations",
    "brier": "Brier score, relative to the training class rates (1 = no better than them)",
    "energy": "energy score, in standardized units",
    "variogram": "variogram score, in standardized units",
    "tail_excess": "tail excess",
    "tail_imbalance": "tail imbalance",
}
#: Shorter wording for a figure that is a few inches wide.
_SHORT_UNITS = {
    "crps": "CRPS (training SDs)",
    "brier": "Brier score (1 = marginal rates)",
    "energy": "energy score",
    "variogram": "variogram score",
    "tail_excess": "tail excess",
    "tail_imbalance": "tail imbalance",
}
_OWN_INTERVALS = ("candidate", "baseline", "candidate_ci_lower", "candidate_ci_upper",
                  "baseline_ci_lower", "baseline_ci_upper")
_REQUIRED = ("slice", "column", "metric", "n_paired", "delta", "ci_lower", "ci_upper")
_JOINT_LABEL = "all columns (joint)"
_OWN_NOTE = (
    "Left: each model's mean score with its own interval. These can overlap even when the difference is "
    "clear; compare the models in the right panel."
)
_DIFFERENCE_NOTE = (
    "Right: paired difference, candidate minus baseline, over inputs scorable in both models{n}. {bars} "
    "Pointwise, not adjusted across columns, scores or slices."
)
_MODEL_MARKERS = {"candidate": "o", "baseline": "s"}
#: Narrower than this (inches), the panel of each model's own score does not fit beside the difference.
_TWO_PANELS_MIN_WIDTH = 5.0


def _row_labels(rows: pd.DataFrame) -> list[str]:
    return [_JOINT_LABEL if pd.isna(column) else str(column) for column in rows["column"]]


def _short(style: Style) -> bool:
    """Whether the figure is drawn for the page, where words and numbers are kept short."""
    return style.name == "paper"


def _fitted(text: str, ax, size: float, style: Style) -> str:
    """On a page, the text wrapped to the width of the axes, so a label never runs past the figure."""
    if not _short(style):
        return text
    inches = ax.get_position().width * ax.figure.get_figwidth()
    return "\n".join(wrap(text, max(int(inches * 72 / (0.55 * size)), 10)))


def _style_axis(ax, style: Style) -> None:
    """Forest-plot axes: no left rule or ticks, faint vertical grid, few enough x ticks to stay legible."""
    from matplotlib.ticker import MaxNLocator

    style_panel(ax, left_spine=False, tick_length=0.0, grid_x=True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4 if _short(style) else 6))


def _row_separators(ax, n: int, style: Style) -> None:
    """A faint line between neighbouring rows, so each column's marks and numbers read as one row."""
    for position in range(n - 1):
        ax.axhline(position + 0.5, color=style.rule, lw=style.hairline, zorder=0, gid="row-separator")


def _interval_note(has_interval: bool, mean: float, lower: float, upper: float) -> str:
    """Words for an interval that would otherwise look missing: a lone dot."""
    if not has_interval:
        return "no interval"
    return "zero spread" if upper - lower <= 1e-9 * max(1.0, abs(mean)) else ""


def _draw_scores(ax, rows: pd.DataFrame, metric: str, style: Style) -> None:
    """Each model's own mean score and its interval, one pair of marks per row."""
    n = len(rows)
    y = np.arange(n)[::-1]
    low, high = [], []
    models = ((0.16, "candidate", style.candidate), (-0.16, "baseline", style.baseline))
    for offset, key, color in models:
        mean = rows[key].to_numpy(dtype=float)
        lower = rows[f"{key}_ci_lower"].to_numpy(dtype=float)
        upper = rows[f"{key}_ci_upper"].to_numpy(dtype=float)
        shown = np.isfinite(mean)
        has_interval = shown & np.isfinite(lower) & np.isfinite(upper)
        if has_interval.any():
            ax.hlines(y[has_interval] + offset, lower[has_interval], upper[has_interval],
                      colors=color, linewidth=1.6 if _short(style) else 2.0, zorder=2)
            for end in (lower[has_interval], upper[has_interval]):
                ax.vlines(end, y[has_interval] + offset - 0.1, y[has_interval] + offset + 0.1,
                          colors=color, linewidth=1.2 if _short(style) else 1.6, zorder=2)
        ax.scatter(
            mean[shown], y[shown] + offset, color=color, marker=_MODEL_MARKERS[key],
            s=16 if _short(style) else 30, edgecolors=style.panel, linewidths=0.5, zorder=3,
        )
        for i in np.flatnonzero(shown):
            note = _interval_note(has_interval[i], mean[i], lower[i], upper[i])
            if note:
                ax.annotate(note, (mean[i], y[i] + offset), xytext=(5, 0), textcoords="offset points",
                            va="center", fontsize=style.small - 0.5, color=style.muted)
        low += [mean[shown], lower[has_interval]]
        high += [mean[shown], upper[has_interval]]
    low, high = np.concatenate(low), np.concatenate(high)
    if low.size == 0:
        # Every own score missing: keep a readable axis; the difference panel still carries the story.
        ax.set_xlim(-0.05, 1.0)
    else:
        low_end, high_end = float(low.min()), float(high.max())
        span = max(high_end - min(low_end, 0.0), 1e-9)
        # Room on both sides, so a mark exactly at zero is not cut by the axis edge.
        ax.set_xlim(min(low_end, 0.0) - 0.03 * span, high_end + (0.2 if _short(style) else 0.12) * span)
    ax.set_yticks(y, ["\n".join(wrap(label, 24)) for label in _row_labels(rows)])
    ax.set_ylim(-0.7, n - 0.3)
    _row_separators(ax, n, style)
    title = _fitted(_TITLES.get(metric, metric), ax, style.title, style)
    ax.set_title(title, loc="left", fontsize=style.title, fontweight="bold", pad=4)
    units = (_SHORT_UNITS if _short(style) else _UNITS).get(metric, metric)
    label = _fitted(f"Each model's score: {units}", ax, style.label, style)
    ax.set_xlabel(label, fontsize=style.label, color=style.ink, labelpad=3)
    _style_axis(ax, style)


def _verdict_color(directional: bool, lower: float, upper: float, style: Style) -> str:
    if not directional or not (np.isfinite(lower) and np.isfinite(upper)):
        return style.unclear
    if upper < 0:
        return style.better  # the interval lies below zero: the candidate scores lower
    if lower > 0:
        return style.worse
    return style.unclear


def _estimate_text(delta: float, lower: float, upper: float, count: int, style: Style) -> str:
    """The numbers printed beside a row. On a page the count of inputs goes in the caption instead."""
    if _short(style):
        return f"{delta:+.3g} [{lower:+.3g}, {upper:+.3g}]"
    return f"{delta:+.3g}   [{lower:+.3g}, {upper:+.3g}]   n={count}"


def _draw_difference(
    ax, rows: pd.DataFrame, metric: str, candidate: str, baseline: str, style: Style, *, beside_scores: bool,
) -> None:
    directional = metric in _LOWER_IS_BETTER
    n = len(rows)
    y = np.arange(n)[::-1]
    delta = rows["delta"].to_numpy(dtype=float)
    lower = rows["ci_lower"].to_numpy(dtype=float)
    upper = rows["ci_upper"].to_numpy(dtype=float)
    shown = np.isfinite(delta)
    has_interval = shown & np.isfinite(lower) & np.isfinite(upper)
    colors = [_verdict_color(directional, lower[i], upper[i], style) for i in range(n)]
    thick = 1.8 if _short(style) else 2.4
    if has_interval.any():
        bar_colors = [c for c, ok in zip(colors, has_interval, strict=True) if ok]
        ax.hlines(
            y[has_interval], lower[has_interval], upper[has_interval],
            colors=bar_colors, linewidth=thick, zorder=2,
        )
    if shown.any():
        point_colors = [c for c, ok in zip(colors, shown, strict=True) if ok]
        ax.scatter(delta[shown], y[shown], c=point_colors, s=18 if _short(style) else 34,
                   edgecolors=style.panel, linewidths=0.5, zorder=3)
    for i, (yi, count) in enumerate(zip(y, rows["n_paired"].to_numpy(), strict=True)):
        if has_interval[i]:
            # End caps make the bar read as an interval, not as a line segment of arbitrary length.
            for end in (lower[i], upper[i]):
                cap = {"color": colors[i], "lw": thick - 0.4, "solid_capstyle": "butt", "zorder": 2}
                ax.plot([end, end], [yi - 0.14, yi + 0.14], **cap)
            text = _estimate_text(delta[i], lower[i], upper[i], int(count), style)
        elif shown[i]:
            text = f"{delta[i]:+.3g}   no interval" + ("" if _short(style) else f"   n={int(count)}")
        else:
            text = "not scorable"
        ax.annotate(text, (1.02, yi), xycoords=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=style.small if _short(style) else style.note, color=style.muted,
                    annotation_clip=False)

    ax.axvline(0.0, color=style.ink, lw=0.8 if _short(style) else 1.0, zorder=1)
    ax.set_yticks(y, ["\n".join(wrap(label, 24)) for label in _row_labels(rows)])
    ax.set_ylim(-0.7, n - 0.3)
    _row_separators(ax, n, style)
    extent = np.concatenate([delta[shown], lower[has_interval], upper[has_interval], [0.0]])
    reach = max(1.15 * float(np.abs(extent).max()), 1e-9)
    ax.set_xlim(-reach, reach)
    if beside_scores:
        ax.set_title("Paired difference", loc="left", fontsize=style.title, fontweight="bold", pad=4)
    else:
        title = _fitted(_TITLES.get(metric, metric), ax, style.title, style)
        ax.set_title(title, loc="left", fontsize=style.title, fontweight="bold", pad=4)
    # Beside the scores panel the units are already stated there, and a second long label would collide.
    units = (_SHORT_UNITS if _short(style) else _UNITS).get(metric, metric)
    where = "same units" if _short(style) else "the units on the left"
    label = f"Difference in {where if beside_scores else units}: {candidate} \u2212 {baseline}"
    ax.set_xlabel(_fitted(label, ax, style.label, style), fontsize=style.label, color=style.ink, labelpad=3)
    _style_axis(ax, style)
    if beside_scores:
        ax.tick_params(labelleft=False)


def _keys(
    figure, x_models: float, x_difference: float, top: float, candidate: str, baseline: str, style: Style,
    *, own: bool, directional: bool,
) -> None:
    """One key per side above the first row: the models on the left, the verdict colours on the right."""
    from matplotlib.lines import Line2D

    def entry(color, label, marker="o"):
        return Line2D([], [], marker=marker, ms=5 if _short(style) else 6, lw=1.6, color=color,
                      markeredgecolor=style.panel, label=label)

    def place(entries, x, title):
        legend = figure.legend(
            handles=entries, loc="upper left", bbox_to_anchor=(x, top), ncol=len(entries), frameon=False,
            fontsize=style.label, title=title, title_fontsize=style.label, handletextpad=0.3,
            columnspacing=1.0 if _short(style) else 1.4, alignment="left",
        )
        legend.get_title().set_color(style.muted)

    if own:
        place([entry(style.candidate, candidate, _MODEL_MARKERS["candidate"]),
               entry(style.baseline, baseline, _MODEL_MARKERS["baseline"])], x_models,
              "Models (left)" if _short(style) else "Models (left panels)")
    if directional:
        suffix = "" if _short(style) else " (lower score)"
        verdicts = [
            entry(style.better, f"{candidate} better{suffix}"),
            entry(style.worse, f"{baseline} better{suffix}"),
            entry(style.unclear, "no clear difference" if not _short(style) else "unclear"),
        ]
    else:
        verdicts = [entry(style.unclear, "signed shift: no better direction")]
    title = "Difference"
    if own:
        title = "Difference (right)" if _short(style) else "Difference (right panels)"
    place(verdicts, x_difference, title)


def _select(comparison: pd.DataFrame, slice: str, metrics: Sequence[str] | None):
    """Validate the table: its rows for the slice, the scores to draw, and those with nothing to draw."""
    missing = [name for name in _REQUIRED if name not in comparison.columns]
    if missing:
        raise ValueError(f"comparison is missing columns {missing}; pass the table from per_input.compare")
    chosen = comparison[comparison["slice"] == slice]
    if chosen.empty:
        known = sorted(comparison["slice"].unique())
        raise ValueError(f"slice {slice!r} is not in the table; slices are {known}")
    present = list(dict.fromkeys(chosen["metric"]))
    unscorable: list[str] = []
    if metrics is None:
        metrics = [metric for metric in present if metric in _LOWER_IS_BETTER]
        # A score with no scorable row anywhere (joint scores with one numerical column) has nothing to draw.
        unscorable = [m for m in metrics if not np.isfinite(chosen.loc[chosen["metric"] == m, "delta"]).any()]
        metrics = [metric for metric in metrics if metric not in unscorable]
    else:
        unknown = [metric for metric in metrics if metric not in present]
        if unknown:
            raise ValueError(f"metrics {unknown} are not in the table for slice {slice!r}; it has {present}")
    if not metrics:
        raise ValueError(f"no scores to plot for slice {slice!r}; the table has {present}")
    return chosen, list(metrics), unscorable


def _figure_and_grid(
    figure_class, panels: list[pd.DataFrame], style: Style, *, own: bool, figsize: tuple[float, float] | None,
):
    """The figure and its grid, laid out in inches: a row per score, two columns when own scores are shown."""
    rows = [len(panel) for panel in panels]
    short = _short(style)
    row_height = 0.27 if short else 0.42
    gap = 0.78 if short else 1.1  # between two scores: title, tick labels and axis label
    top_in, bottom_in = (0.78, 0.62 if own else 0.85) if short else (0.95, 1.5)
    char = 0.55 * style.tick / 72  # inches per character of a tick label
    longest = max(max(len(label) for label in _row_labels(panel)) for panel in panels)
    label_in = char * min(longest, 24) + 0.15
    numbers_in = (27 if short else 38) * 0.55 * (style.small if short else style.note) / 72 + 0.12
    heights = [n * row_height for n in rows]
    if figsize is None:
        width = style.width or (13.0 if own else 9.6)
        height = top_in + bottom_in + sum(heights) + gap * (len(rows) - 1)
        figsize = (width, height)
    width, height = figsize
    figure = figure_class(figsize=figsize, dpi=FIGURE_DPI, facecolor=style.figure)
    grid = figure.add_gridspec(
        len(panels), 2 if own else 1, height_ratios=heights, hspace=gap / (sum(heights) / len(heights)),
        wspace=0.08 if short else 0.1, width_ratios=[1.0, 0.8] if own else None,
        left=label_in / width, right=1 - numbers_in / width, top=1 - top_in / height,
        bottom=bottom_in / height,
    )
    return figure, grid


def _note(*, own: bool, confidence: float | None, unscorable: list[str], counts: tuple[int, int]) -> str:
    """The note for the footer or the caption: one short paragraph per topic."""
    bars = (
        f"Bars are {100 * confidence:g}% intervals."
        if confidence is not None
        else "Bars are the intervals supplied in the table (their level is not recorded there)."
    )
    low, high = counts
    n = f" ({low} inputs)" if low == high else f" ({low} to {high} inputs per row)"
    paragraphs = [_OWN_NOTE] if own else []
    paragraphs.append(_DIFFERENCE_NOTE.format(bars=bars, n=n))
    if unscorable:
        paragraphs.append(
            f"Not drawn, because no row could be scored: {', '.join(unscorable)}. "
            "The joint scores need at least two numerical columns generated together."
        )
    return "\n".join(paragraphs)


def plot_paired_deltas(
    comparison: pd.DataFrame,
    *,
    slice: str = "all",
    metrics: Sequence[str] | None = None,
    candidate: str = "candidate",
    baseline: str = "baseline",
    confidence: float | None = None,
    figsize: tuple[float, float] | None = None,
):
    """Figure of a :func:`synthscore.per_input.compare` table: one row per column, a pair of panels per score.

    The right panel of each pair shows the paired difference, candidate minus baseline, as a point with its
    interval as a bar. One colour means the whole interval lies below zero (the candidate has the lower,
    better score), another that it lies above zero, and grey that the interval includes zero or is
    unavailable. That is a reading of the supplied intervals only: they are pointwise and are not adjusted
    for the number of
    columns or scores shown. A key above the panels names the colours; position relative to the zero line says
    the same, so the figure also reads in greyscale.

    When the table also carries each model's own interval (``candidate_ci_lower`` and its siblings, returned
    by :func:`synthscore.per_input.compare`), the left panel shows each model's own mean score with its
    interval, the candidate as circles and the baseline as squares, with its own key. Those colours differ
    from the verdict colours on purpose. Overlapping own intervals do not make the models indistinguishable,
    because both are scored on the same inputs: read the difference panel for that. A score that is identical
    on every input has a zero-width interval, which is labelled "zero spread" so it is not mistaken for a
    missing one. A table without the own columns gets the difference panel only, and so does a figure
    narrower than 5 inches, where the two panels and the printed numbers do not fit side by side.

    ``slice`` picks one slice of the table. ``metrics`` defaults to every score in the table for which lower
    is better (CRPS, Brier, energy, variogram), in table order. The signed tail scores can be requested by
    name. They have no better direction, so they are drawn in grey. ``candidate`` and ``baseline`` only name
    the two models. The table does not record the confidence level of its intervals, so the note says so
    unless ``confidence`` is given (the value passed to :func:`synthscore.per_input.compare`, used only for
    that label).

    Inside ``with paper_style():`` the figure is drawn at page width with short wording, and the note is not
    drawn. The note is always stored as ``figure.synthscore_note``, for the caption. Returns a Matplotlib
    ``Figure``, which is not attached to pyplot.
    """
    _, figure_class = require_matplotlib()
    if confidence is not None and not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    style = current_style()
    chosen, metrics, unscorable = _select(comparison, slice, metrics)
    panels = [chosen[chosen["metric"] == metric] for metric in metrics]
    width = figsize[0] if figsize else (style.width or 13.0)
    # each model's own score is drawn only when the figure is wide enough to hold it beside the difference
    own = all(name in chosen.columns for name in _OWN_INTERVALS) and width >= _TWO_PANELS_MIN_WIDTH
    figure, grid = _figure_and_grid(figure_class, panels, style, own=own, figsize=figsize)
    for index, (panel, metric) in enumerate(zip(panels, metrics, strict=True)):
        if own:
            scores = figure.add_subplot(grid[index, 0])
            _draw_scores(scores, panel, metric, style)
            difference = figure.add_subplot(grid[index, 1], sharey=scores)
            _draw_difference(difference, panel, metric, candidate, baseline, style, beside_scores=True)
        else:
            axis = figure.add_subplot(grid[index])
            _draw_difference(axis, panel, metric, candidate, baseline, style, beside_scores=False)
    x_models = grid[0, 0].get_position(figure).x0
    x_difference = grid[0, 1].get_position(figure).x0 if own else x_models
    key_top = 1 - 0.1 / figure.get_figheight()
    _keys(figure, x_models, x_difference, key_top, candidate, baseline, style, own=own,
          directional=any(metric in _LOWER_IS_BETTER for metric in metrics))
    paired = pd.concat(panels)["n_paired"].to_numpy()
    counts = (int(paired.min()), int(paired.max())) if paired.size else (0, 0)
    put_note(figure, _note(own=own, confidence=confidence, unscorable=unscorable, counts=counts))
    return figure
