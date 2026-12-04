"""Summary of paired differences across many tables: one row per table, and the mean over tables."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .._results import SCORES
from ._benchmark import BenchmarkReport
from ._paired_plots import _LOWER_IS_BETTER, _SHORT_UNITS, _TITLES, _UNITS, _verdict_color
from ._panels import panel_figure
from ._specs import label
from ._style import current_style, put_note
from ._theme import require_matplotlib, style_panel

__all__ = ["per_table_deltas", "plot_paired_summary"]

_LABELLED_ROWS = 30  # beyond this many tables the rows are not named
_NOTE = (
    "Each grey-ruled row is one table: the paired difference {candidate} minus {baseline} in the score named "
    "above, with its interval from the table's own inputs when given. Colour follows the table's interval "
    "as in the per-input plot. The bold bottom row is the mean over tables, each weighted equally, with a "
    "t-interval across tables at {level:g}%; it speaks about tables like these, not about one table. "
    "{count_text}"
)


def _from_benchmark(report: BenchmarkReport, generator: str | None) -> tuple[pd.DataFrame, str, str]:
    """Per-table rows, candidate and baseline names from a ``summarize_benchmark`` report.

    ``error_delta`` is candidate minus baseline error on the matched tables, so below zero favours the
    candidate; tables the report counts as tied are carried so they are drawn grey.
    """
    effects = report.dataset_effects
    generators = list(dict.fromkeys(effects["generator"]))
    if generator is None:
        if len(generators) != 1:
            raise ValueError(f"the report has several generators {generators}; pass generator=")
        generator = generators[0]
    if generator not in generators:
        raise ValueError(f"generator {generator!r} is not in the report; it has {generators}")
    part = effects[effects["generator"] == generator]
    frame = pd.DataFrame({
        "dataset": part["dataset"], "metric": part["metric"], "delta": part["error_delta"].astype(float),
        "tied": part["tied"].astype(bool),
    })
    return frame, generator, str(part["baseline"].iloc[0])


def _title(metric: str) -> str:
    return _TITLES.get(metric) or (label(metric) if metric in SCORES else metric)


def _directional(metric: str) -> bool:
    return metric in _LOWER_IS_BETTER or (metric in SCORES and SCORES[metric].better == "lower")


def per_table_deltas(comparisons: Mapping[str, pd.DataFrame], *, slice: str = "all") -> pd.DataFrame:
    """One paired difference per table and score, for :func:`plot_paired_summary`.

    ``comparisons`` maps a table name to its :func:`synthscore.per_input.compare` result. For each score the
    column differences of the chosen ``slice`` are averaged with equal weight, so a table with many columns
    does not count more than one with few. The columns of a table share inputs, so their intervals cannot
    be combined into one: the result has no interval and the plot colours each table by the sign of its
    difference.
    """
    rows = []
    for name, table in comparisons.items():
        chosen = table[table["slice"] == slice]
        if chosen.empty:
            raise ValueError(f"table {name!r} has no rows for slice {slice!r}")
        for metric, part in chosen.groupby("metric", sort=False):
            delta = part["delta"].to_numpy(dtype=float)
            delta = delta[np.isfinite(delta)]
            mean = delta.mean() if delta.size else np.nan
            rows.append({"dataset": name, "metric": metric, "delta": mean, "n_columns": int(delta.size)})
    if not rows:
        raise ValueError("comparisons is empty")
    return pd.DataFrame(rows)


def _summary(delta: np.ndarray, level: float) -> tuple[float, float, float]:
    """Mean over tables and its t-interval; the interval is NaN with fewer than three tables."""
    from scipy import stats

    finite = delta[np.isfinite(delta)]
    mean = float(finite.mean()) if finite.size else np.nan
    if finite.size < 3:
        return mean, np.nan, np.nan
    half = float(stats.t.ppf(0.5 + level / 2, finite.size - 1) * finite.std(ddof=1) / np.sqrt(finite.size))
    return mean, mean - half, mean + half


def plot_paired_summary(
    results: pd.DataFrame | BenchmarkReport,
    *,
    candidate: str | None = None,
    baseline: str | None = None,
    generator: str | None = None,
    metrics: Sequence[str] | None = None,
    confidence: float = 0.95,
    sort: bool = True,
    figsize: tuple[float, float] | None = None,
):
    """Paired differences of a candidate against a baseline over many tables, one panel per score.

    ``results`` may be a :class:`~synthscore.reporting.BenchmarkReport` from ``summarize_benchmark``: its
    matched per-dataset error differences are drawn, ties in grey, with ``generator`` choosing the candidate
    when the report has several. Otherwise it has one row per table and score: ``dataset``, ``metric``,
    ``delta`` (candidate minus baseline), and optionally ``ci_lower`` and ``ci_upper`` of that difference on
    the table's own inputs, for example one ``slice == "all"`` row of
    :func:`synthscore.per_input.compare` per table. Scores that are lower-is-better (CRPS, Brier, energy,
    variogram) get the better / worse colours; any other score is drawn grey. Rows are sorted by difference
    unless ``sort`` is False. The bottom row is the mean over tables with a t-interval across tables, and
    the note counts the tables the candidate wins. With more than 30 tables the rows are not named.
    """
    _, figure_class = require_matplotlib()
    from matplotlib.lines import Line2D

    style = current_style()
    from_report = isinstance(results, BenchmarkReport)
    if from_report:
        results, found_candidate, found_baseline = _from_benchmark(results, generator)
        candidate, baseline = candidate or found_candidate, baseline or found_baseline
    candidate, baseline = candidate or "candidate", baseline or "baseline"
    needed = ["dataset", "metric", "delta"]
    absent = [name for name in needed if name not in results.columns]
    if absent:
        raise ValueError(f"results is missing columns {absent}")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    has_interval = {"ci_lower", "ci_upper"} <= set(results.columns)
    present = list(dict.fromkeys(results["metric"]))
    metrics = list(metrics) if metrics is not None else present
    unknown = [m for m in metrics if m not in present]
    if unknown:
        raise ValueError(f"metrics {unknown} are not in results; it has {present}")
    page = style.name == "paper"
    tables = results["dataset"].nunique()
    long = tables > _LABELLED_ROWS
    rows_height = (0.075 if page else 0.1) if long else (0.17 if page else 0.24)
    row_total = tables + 2
    figure, axes = panel_figure(
        figure_class, style, len(metrics), max_cols=3, aspect=1.0, figsize=figsize, min_panel=2.4,
        screen_panel=4.0, extra_in=0.4,
    )
    if not figsize:
        tall = rows_height * row_total + (1.2 if page else 1.6)
        figure.set_size_inches(figure.get_figwidth(), min(tall, 8.5 if page else 14.0))
    wins, total = {}, {}
    grey_used = False
    for ax, metric in zip(axes, metrics, strict=True):
        part = results[results["metric"] == metric].drop_duplicates("dataset")
        part = part.sort_values("delta") if sort else part
        delta = part["delta"].to_numpy(dtype=float)
        lower = part["ci_lower"].to_numpy(dtype=float) if has_interval else np.full(delta.size, np.nan)
        upper = part["ci_upper"].to_numpy(dtype=float) if has_interval else np.full(delta.size, np.nan)
        directional = from_report or _directional(metric)
        y = np.arange(len(part))[::-1] + 2.0
        colors = [_verdict_color(directional, lo, hi, style) for lo, hi in zip(lower, upper, strict=True)]
        if not has_interval and directional:
            colors = [style.better if d < 0 else style.worse if d > 0 else style.unclear for d in delta]
        if "tied" in part:
            colors = [style.unclear if tie else c for c, tie in zip(colors, part["tied"], strict=True)]
        line = 0.6 if long else (1.0 if page else 1.8)
        for yi, lo, hi, c in zip(y, lower, upper, colors, strict=True):
            if np.isfinite(lo) and np.isfinite(hi):
                ax.hlines(yi, lo, hi, color=c, lw=line, zorder=2)
        ax.scatter(delta, y, s=5 if long else (14 if page else 30), color=colors, zorder=3, linewidths=0)
        mean, mean_lo, mean_hi = _summary(delta, confidence)
        if np.isfinite(mean_lo):
            ax.hlines(0.5, mean_lo, mean_hi, color=style.ink, lw=1.6 if page else 3.0, zorder=3)
        ax.scatter([mean], [0.5], s=10 if page else 40, color=style.ink, marker="D", zorder=4, linewidths=0)
        ax.axvline(0, color=style.ink, lw=0.9, zorder=1)
        ax.axhline(1.25, color=style.rule, lw=style.hairline, zorder=0)
        if long:
            ax.set_yticks([0.5], ["mean"], fontsize=style.tick)
        else:
            names = [str(d) for d in part["dataset"]][::-1]
            ax.set_yticks([0.5, *y], ["mean", *names], fontsize=style.tick)
        ax.set_ylim(-0.2, len(part) + 2.2)
        ax.set_ylabel("Table, sorted by difference" if sort else "Table", fontsize=style.label, labelpad=2)
        title = _title(metric)
        ax.set_title(title, loc="left", fontsize=style.title, fontweight="bold", pad=3 if page else 6)
        units = (_SHORT_UNITS if page else _UNITS).get(metric, "")
        if from_report:
            words = f"Error difference, {candidate} \u2212 {baseline}"
        else:
            words = f"Difference{' in ' + units if units else ''}"
        ax.set_xlabel(words, fontsize=style.label, labelpad=2)
        style_panel(ax, left_spine=False, tick_length=0.0, grid_x=True)
        ax.tick_params(axis="y", labelsize=style.tick)
        for tick in ax.get_yticklabels()[:1]:
            tick.set_fontweight("bold")
        grey_used = grey_used or any(c == style.unclear for c in colors)
        if directional:
            lower = delta < 0
            if "tied" in part:
                lower &= ~part["tied"].to_numpy(dtype=bool)
            wins[metric], total[metric] = int(lower.sum()), int(np.isfinite(delta).sum())
    handles = [
        Line2D([], [], color=style.better, marker="o", lw=1.6, label=f"{candidate} better"),
        Line2D([], [], color=style.worse, marker="o", lw=1.6, label=f"{baseline} better"),
        Line2D([], [], color=style.unclear, marker="o", lw=1.6, label="unclear or not directional"),
        Line2D([], [], color=style.ink, marker="D", lw=1.6, label="mean over tables"),
    ]
    if not grey_used:
        del handles[2]
    figure.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, fontsize=style.label)
    count_text = " ".join(
        f"{_title(m)}: {candidate} scores lower on {wins[m]} of {total[m]} tables." for m in wins
    )
    put_note(figure, _NOTE.format(candidate=candidate, baseline=baseline, level=100 * confidence,
                                  count_text=count_text))
    return figure
