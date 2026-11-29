"""PDF report for repeated-split evaluation, led by the differences between models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from textwrap import wrap

import numpy as np
import pandas as pd

from .._evaluate import CrossValidationReport
from .._results import SCORES, summarize_folds
from ._distributions import pooled_tables, write_distribution_pages
from ._shared import (
    COLORS,
    INK,
    MUTED,
    PAPER,
    ROW_KEYS,
    SPECIAL_DETAIL_TABLES,
    Chart,
    Line,
    all_ideal,
    column_spreads,
    field_note,
    field_spec,
    field_title,
    gap_span,
    label,
    require_matplotlib,
    row_context,
    score_note,
    score_span,
    set_y_scale,
    special_detail_notes,
    style_axis,
    write_grid_pages,
    write_note_pages,
)

_SCORE_CAVEATS = {
    "per_input.crps": "Even a perfect model scores above 0",
    "per_input.atom_error": "Even a perfect model scores above 0",
}
_SUMMARY_ROWS = 14
# A difference between two series is drawn against at least this share of their error.
_PAIRED_SPAN = .25


@dataclass(frozen=True)
class _ModelGap:
    """How the models with the lowest and highest average error differ on one metric."""

    percent: float  # how much lower the better error is, as a share of the worse one
    better: str
    worse: str
    errors: dict[str, float]  # mean distance from the ideal, for every series
    wins: int  # folds where ``better`` had the smaller error
    losses: int  # folds where ``worse`` had the smaller error
    folds: int  # folds compared, including ties
    pair: tuple[str, str]  # the two names in the order the caller listed them
    missing: bool = False  # ``worse`` has no finite average
    difference: float = 0.0  # ``worse`` average error minus ``better``
    negligible: bool = False  # the difference is under the caller's limit
    splits: int = 0  # splits that at least one compared model could be scored on

    def split_wins(self) -> dict[str, int]:
        counts = {self.better: self.wins, self.worse: self.losses}
        return {name: counts[name] for name in self.pair}

    @property
    def tied(self) -> int:
        return self.folds - self.wins - self.losses

    @property
    def identical(self) -> bool:
        return self.percent == 0 and self.wins == self.losses == 0

    def percent_text(self) -> str:
        if self.missing:
            return "no result"
        if 0 < self.percent < .01:
            return "under 1%"
        return f"{self.percent:.0%}"

    def note(self) -> str:
        """What the win counts under the names do not show. Often empty."""
        if self.identical:
            return "Same result on every split"
        parts = [f"Tied splits: {self.tied}"] if self.tied else []
        if self.negligible:
            parts.append("Difference is under your limit")
        return ". ".join(parts)


@dataclass(frozen=True, eq=False)
class _Metric:
    chart: Chart
    errors: pd.DataFrame  # generator, repeat, fold, value: distance from the ideal
    name: str  # how the summary page refers to it
    summarize: bool = True
    key: str = ""  # how the caller refers to it, such as "spikes.mass_gap"
    limit: float = 0.0  # differences under this do not matter to the caller


def _scorable(errors: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Drop the splits that none of the compared models can be scored on.

    A split where only some of them lack a value stays, and counts against those.
    """
    shown = errors.loc[errors["generator"].isin(models) & errors["value"].notna()]
    usable = pd.MultiIndex.from_frame(shown[["repeat", "fold"]])
    return errors[pd.MultiIndex.from_frame(errors[["repeat", "fold"]]).isin(usable)]


def _model_gap(
    errors: pd.DataFrame, models: Sequence[str], limit: float = 0.0,
) -> _ModelGap | None:
    """Compare the models with the lowest and highest average error, fold by fold."""
    errors = _scorable(errors, models)
    if errors.empty:
        return None
    wide = errors.pivot(index=["repeat", "fold"], columns="generator", values="value")
    wide = wide.reindex(columns=pd.unique(errors["generator"]).tolist())
    # Averaged like the plot diamonds. The long form keeps a missing split as NaN.
    long = wide.reset_index().melt(["repeat", "fold"], var_name="generator", value_name="value")
    means = summarize_folds(long, ["generator"]).set_index("generator")["mean"].to_dict()
    shown = [name for name in models if name in wide]
    if len(shown) < 2:
        return None
    # A model without an average counts as the worst.
    ranked = {name: np.inf if np.isnan(means[name]) else means[name] for name in shown}
    ordered = sorted(shown, key=ranked.get)
    better, worse = ordered[0], ordered[-1]
    a, b = wide[better].to_numpy(dtype=float), wide[worse].to_numpy(dtype=float)
    # With three or more models, these two can both lack a split that another has.
    defined = ~(np.isnan(a) & np.isnan(b))
    # An undefined score beside a defined one counts as the worse of the two.
    a, b = (np.where(np.isnan(v), np.inf, v)[defined] for v in (a, b))
    same = (a == b) | np.isclose(a, b, rtol=1e-12, atol=0)
    low, high = ranked[better], ranked[worse]
    missing = bool(np.isinf(high) and not np.isinf(low))
    if missing:
        percent = 1.0
    elif low == high or np.isclose(low, high, rtol=1e-12, atol=0):
        percent = 0.0
    else:
        percent = float((high - low) / high)
    pair = tuple(name for name in shown if name in (better, worse))
    difference = 0.0 if percent == 0 else float(high - low)
    return _ModelGap(
        percent, better, worse, means, int((a < b)[~same].sum()), int((b < a)[~same].sum()),
        int(a.size), pair, missing, difference, negligible=bool(difference < limit),
        splits=len(wide),
    )


def _ordered(metrics: list[_Metric], models: Sequence[str]) -> list[tuple[_Metric, _ModelGap | None]]:
    """Largest percentage difference first, then those under the caller's limits.

    References do not count. Each plot shows the same splits as its table row.
    """
    paired = []
    for metric in metrics:
        gap = _model_gap(metric.errors, models, metric.limit)
        if gap is not None:
            usable = _scorable(metric.errors, models)[["repeat", "fold"]]
            shown = metric.chart.data.merge(usable.drop_duplicates(), on=["repeat", "fold"])
            metric = replace(metric, chart=replace(metric.chart, data=shown))
        paired.append((metric, gap))

    def key(item: tuple[_Metric, _ModelGap | None]) -> tuple[bool, bool, float]:
        gap = item[1]
        return (True, True, 0.0) if gap is None else (False, gap.negligible, -gap.percent)

    return sorted(paired, key=key)


def _charts(ordered: list[tuple[_Metric, _ModelGap | None]], total: int) -> list[Chart]:
    charts = []
    for metric, gap in ordered:
        if gap is None:
            charts.append(metric.chart)
            continue
        used = f"Uses {gap.splits} of {total} splits" if gap.splits < total else ""
        note = "\n".join(filter(None, (metric.chart.note, gap.note(), used)))
        wins = {} if gap.identical else gap.split_wins()
        charts.append(replace(metric.chart, note=note, wins=wins))
    return charts


@dataclass(frozen=True)
class _Section:
    title: str
    series: list[str]
    charts: list[Chart]
    caveat: str = ""


def _header(report: CrossValidationReport) -> str:
    sizes = report.sizes
    groups = sizes["repeat"].nunique()
    if report.split_method == "custom":
        design = f"Tested on {len(sizes)} custom splits chosen by the user"
    else:
        folds = sizes["fold"].nunique()
        repeated = f", repeated {groups} times" if groups > 1 else ""
        balanced = ", stratified" if report.split_method == "stratified" else ""
        design = (f"Tested on {len(sizes)} train/test splits ({folds}-fold cross-validation"
                  f"{repeated}{balanced})")
    if report.target == "true_process":
        target = f"about {sizes['n_target'].median():,.0f} samples from the true process"
    else:
        target = f"the held-out rows, about {sizes['n_target'].median():,.0f}"
    return (
        f"{design}. Each uses about {sizes['n_train'].median():,.0f} rows to train and "
        f"{sizes['n_holdout'].median():,.0f} to test.\n"
        f"Each split's generated data is compared with {target}."
    )


def _legend(report: CrossValidationReport) -> str:
    runs = len(next(iter(next(iter(report.folds.values())).reports.values())))
    averaged = f" (average of {runs} runs)" if runs > 1 else ""
    return f"Small dot: one test split{averaged}. Diamond: average. Won: test splits with the lower error."


def _plot_folds(ax, chart: Chart, names: list[str], colors: dict[str, str]) -> None:
    """One dot per split and a diamond for the average."""
    style_axis(ax, chart.title, chart.note, chart.line)
    means = summarize_folds(chart.data, ["generator"]).set_index("generator")["mean"]
    extent = [*chart.include] if chart.line is None else [*chart.include, chart.line.level]
    for x, name in enumerate(names):
        points = chart.data.loc[chart.data["generator"] == name]
        values = points["value"].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if not values.size:
            ax.text(x, .35, "No result", ha="center", transform=ax.get_xaxis_transform(), fontsize=8)
            continue
        offsets = np.linspace(-.17, .05, values.size) if values.size > 1 else np.array([-.06])
        ax.plot(x + offsets, values, "o", ms=2.8, alpha=.45, color=colors[name], mew=0)
        extent += [values.min(), values.max()]
        if np.isfinite(means[name]):
            ax.plot(x + .17, means[name], "D", ms=5, color=colors[name])
            text = f"average {means[name]:.3g}"
        else:
            text = f"finite in {values.size} of {len(points)} splits"
        if chart.paired:
            # Below zero the plotted series did better, above zero the baseline did.
            text += f"\nwon {(values < 0).sum()}, lost {(values > 0).sum()}"
            if tied := int((values == 0).sum()):
                text += f", tied {tied}"
        ax.annotate(text, (x, values.max()), xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=7.5, color=INK,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": .6})
    # Each win count sits under its own name, so long names need not be repeated.
    ticks = [
        "\n".join(wrap(name, 22)) + (f"\nwon {chart.wins[name]}" if name in chart.wins else "")
        for name in names
    ]
    ax.set_xticks(range(len(names)), ticks)
    ax.set_xlim(-.55, len(names) - .45)
    set_y_scale(ax, extent, chart.scale, min_span=chart.min_span, highest=chart.highest)
    if chart.paired:
        # Two-line labels need more headroom than single values.
        bottom, top = ax.get_ylim()
        ax.set_ylim(bottom, top + .12 * (top - bottom))


def _distance(points: pd.DataFrame, ideal: float) -> pd.DataFrame:
    return points.assign(value=(points["value"] - ideal).abs())


def _run_average(rows: pd.DataFrame, field: str) -> pd.DataFrame:
    """Average a diagnostic over the runs of each series and split."""
    return (
        rows.groupby(["_generator", "repeat", "fold"], sort=False)[field]
        .agg(lambda v: v.to_numpy(dtype=float).mean()).reset_index()
        .rename(columns={"_generator": "generator", field: "value"})
    )


def _score_metrics(
    report: CrossValidationReport, names: Sequence[str], notes: list[str], skip_perfect: bool,
) -> list[_Metric]:
    metrics = []
    shown = report.per_fold.loc[report.per_fold["generator"].isin(names)]
    for name, points in shown.groupby("metric", sort=False):
        score = SCORES[name]
        if points["value"].isna().all():
            notes.append(f"Overall scores / {label(name)}: not available for this data")
        elif skip_perfect and all_ideal(points["value"], score.ideal):
            notes.append(f"Overall scores / {label(name)}: perfect on every split")
        else:
            better = f"{score.better.title()} is better"
            if name in _SCORE_CAVEATS:
                better += f". {_SCORE_CAVEATS[name]}"
            note = score_note(name, better)
            chart = Chart(label(name), note, points, min_span=score_span(name), highest=score.bounds[1])
            metrics.append(_Metric(chart, _distance(points, score.ideal), label(name), key=name))
    return metrics


def _gap_metrics(
    report: CrossValidationReport, names: Sequence[str], notes: list[str], skip_perfect: bool,
) -> list[_Metric]:
    """Signed gaps and retention stay comparable although each fold has its own target."""
    tables: dict[str, list[pd.DataFrame]] = {}
    for (repeat, fold), comparison in report.folds.items():
        for generator, runs in comparison.reports.items():
            if generator not in names:
                continue
            for seed, run in runs.items():
                for name, frame in run.details.items():
                    if not frame.empty:
                        tables.setdefault(name, []).append(
                            frame.assign(_generator=generator, repeat=repeat, fold=fold,
                                         **({"_seed": seed} if name in SPECIAL_DETAIL_TABLES else {})))
    metrics = []
    spreads = column_spreads(tables.get("numerical", []))
    for name, frames in tables.items():
        table = pd.concat(frames, ignore_index=True)
        if name in SPECIAL_DETAIL_TABLES:
            special_detail_notes(name, table, notes)
            continue
        if name not in ROW_KEYS:
            raise ValueError(f"Unregistered diagnostic detail table: {name}")
        keys = ROW_KEYS[name]
        fields = {
            field: spec for field in table.columns
            if (spec := field_spec(field, name)).show_ideal
        }
        if not fields:
            continue
        for key, rows in table.groupby(keys if len(keys) > 1 else keys[0], dropna=False, sort=False):
            context = row_context(name, key)
            for field, spec in fields.items():
                title = field_title(name, field, report.target)
                path = f"{label(name)} / {context} / {title}"
                if rows[field].isna().all():
                    notes.append(f"{path}: not available")
                    continue
                if skip_perfect and all_ideal(rows[field], spec.ideal):
                    notes.append(f"{path}: perfect on every split")
                    continue
                points = _run_average(rows, field)
                # Measured run by run, so that errors in opposite directions do not cancel.
                distances = _run_average(rows.assign(**{field: (rows[field] - spec.ideal).abs()}), field)
                found = len(points[["repeat", "fold"]].drop_duplicates())
                note = field_note(context, field, spec)
                if found < len(report.folds):
                    note += f" (only in {found} of {len(report.folds)} splits)"
                # One column's values at 0 and at 1,000, say, share one y-axis, so
                # that their gaps can be compared by eye. Percentile gaps are in
                # the column's units, so only the same column is shared.
                column = key[0] if isinstance(key, tuple) else key
                same_unit = table[table[keys[0]] == column] if len(keys) > 1 else rows
                per_split = same_unit.groupby(["_generator", "repeat", "fold", *keys[1:]])[field]
                averages = per_split.agg(lambda v: v.to_numpy(dtype=float).mean())
                finite = averages[np.isfinite(averages)]
                chart = Chart(
                    title, note, points, Line("Perfect", spec.ideal, measured=False),
                    spec.scale, min_span=gap_span(name, field, column, spreads),
                    include=(finite.min(), finite.max()) if len(finite) else (),
                )
                # Retention restates the frequency gap as a ratio, so the summary lists only one.
                metrics.append(_Metric(
                    chart, distances, f"{title}: {context}",
                    summarize=field != "retention", key=f"{name}.{field}",
                ))
    return metrics


def _paired_section(
    report: CrossValidationReport, scores: list[tuple[_Metric, _ModelGap | None]],
    other: str, baseline: str, notes: list[str],
) -> _Section:
    """Per-split differences in each overall score, in the order of the score plots."""
    differences = report.paired(baseline)
    by_label = {
        label(name): rows for name, rows in
        differences.loc[differences["generator"] == other].groupby("metric", sort=False)
    }
    charts = []
    for metric, _ in scores:
        points = by_label[metric.name]
        if points["error_delta"].isna().all():
            continue
        if all_ideal(points["error_delta"], 0.0):
            notes.append(f"{other} and {baseline} / {metric.name}: same result on every split")
            continue
        typical = metric.errors.loc[metric.errors["generator"].isin([other, baseline]), "value"]
        typical = typical[np.isfinite(typical)]
        charts.append(Chart(
            metric.name,
            f"Error of {other} minus error of {baseline}, for each split.\n"
            f"Below 0: {other} did better. Above 0: {baseline} did better",
            points.assign(value=points["error_delta"]),
            # The baseline is the zero line, so name the line after it.
            line=Line("Same as\n" + "\n".join(wrap(baseline, 11)), 0.0, measured=False),
            scale="signed", paired=True,
            min_span=_PAIRED_SPAN * max(
                float(typical.mean()) if len(typical) else 0.0, metric.chart.min_span),
        ))
    return _Section(f"{other} compared with {baseline}", [other], charts)


def _summary_figure(
    title: str, subject: str, header: str, ranked: list[tuple[_Metric, _ModelGap]],
    identical: int, names: list[str], models: list[str], colors: dict[str, str], total: int,
):
    """A table of one kind of metric, sorted by percentage difference."""
    _, figure_type = require_matplotlib()
    # Each series beyond three gets its own column, so headings never collide.
    base, extra = 13.0, 1.3 * max(0, len(names) - 3)
    width = base + extra
    figure = figure_type(figsize=(width, 8.3), facecolor=PAPER)

    def across(x, *, after_series=False):
        """Keep the layout's inches fixed while the series columns take the extra width."""
        return (x * base + (extra if after_series else 0)) / width

    def write(x, y, text, **options):
        figure.text(x, y, text, **{"fontsize": 8.5, "color": INK, "va": "center", **options})

    left = across(.04)
    write(left, .945, title, fontsize=20, weight="bold")
    write(left, .898, subject, fontsize=12, weight="bold")
    write(left, .852, header, fontsize=9, color=MUTED, linespacing=1.5)
    shown = ranked[:_SUMMARY_ROWS]
    if not shown:
        write(left, .797, "These give the same result on every measure.", fontsize=10, weight="bold")

    spacing = (extra + .2 * base) / max(1, len(names) - 1)
    columns = [(.45 * base + spacing * index) / width for index in range(len(names))]
    top = .74
    write(across(.36), top + .047, "Average error, with test splits won in brackets",
          fontsize=8.5, color=MUTED)
    write(left, top, "Measure", weight="bold")
    for x, name in zip(columns, names, strict=True):
        shade = colors[name] if name in models else MUTED
        heading = "\n".join(wrap(name, 13)) + ("" if name in models else "\n(reference)")
        write(x, top, heading, ha="right", weight="bold", color=shade)
    winner_x, difference_x, percent_x = (
        across(x, after_series=True) for x in (.69, .865, .945))
    write(winner_x, top, "Lower average\nerror", weight="bold")
    write(difference_x, top, "Error\ndifference", ha="right", weight="bold")
    write(percent_x, top, "Lower\nerror by", ha="right", weight="bold")

    for row, (metric, gap) in enumerate(shown):
        y = .683 - row * .039
        used = f" [{gap.splits}/{total} splits]" if gap.splits < total else ""
        room = 56 - len(used)
        name_text = (metric.name if len(metric.name) <= room else metric.name[:room - 1] + "…") + used
        write(left, y, name_text)
        texts = {
            name: "none" if np.isnan(gap.errors.get(name, np.nan)) else f"{gap.errors[name]:.3g}"
            for name in names
        }
        wins = gap.split_wins()
        for x, name in zip(columns, names, strict=True):
            cell = f"{texts[name]}  ({wins[name]})" if name in wins else texts[name]
            write(x, y, cell, ha="right", color=INK if name in models else MUTED)
        # Do not name a winner when the two printed errors look the same.
        tie = texts[gap.better] == texts[gap.worse]
        if gap.negligible:
            write(winner_x, y, "under your limit", color=MUTED)
        else:
            write(winner_x, y, "about equal" if tie else gap.better,
                  weight="normal" if tie else "bold", color=MUTED if tie else colors[gap.better])
        write(difference_x, y, "no result" if gap.missing else f"{gap.difference:.2g}", ha="right")
        write(percent_x, y, gap.percent_text(), ha="right")

    foot = [
        "Error: each run's distance from a perfect result (a gap of 0, or a ratio of 1), averaged.",
        'Rows are sorted by "Lower error by". Tied splits count for neither side.',
    ]
    if any(gap.splits < total for _, gap in shown):
        foot.append("[k/n splits]: the row uses only the splits that a compared series could be scored on.")
    limits = [f"{metric.name} {metric.limit:g}" for metric, gap in shown if gap.negligible]
    if limits:
        foot += wrap(f"Under your limits: {'; '.join(limits)}.", 170)
    if len(models) > 2:
        foot.append("Each row compares the lowest and highest average error.")
    hidden = len(ranked) - len(shown)
    if hidden:
        foot.append(f"{hidden} more rows are not listed.")
    if identical:
        foot.append(f"Identical results, not listed: {identical}.")
    for index, line in enumerate(foot):
        write(left, .105 - index * .022, line, fontsize=8, color=MUTED)
    return figure


def _check_limits(
    negligible: Mapping[str, float] | None, report: CrossValidationReport,
) -> Mapping[str, float]:
    """Reject misspelled measures, which would otherwise be silently ignored."""
    limits = dict(negligible or {})
    known = set(report.per_fold["metric"])
    for comparison in report.folds.values():
        for runs in comparison.reports.values():
            for run in runs.values():
                known.update(
                    f"{table}.{field}"
                    for table, frame in run.details.items()
                    for field in frame.columns
                    if table not in SPECIAL_DETAIL_TABLES
                    and field_spec(field, table).show_ideal
                    and field != "retention"
                )
    if unknown := sorted(set(limits) - known):
        raise ValueError(f"unknown measures in negligible: {unknown}. Choose from {sorted(known)}.")
    if any(not np.isfinite(limit) or limit <= 0 for limit in limits.values()):
        raise ValueError("negligible limits must be positive numbers")
    return limits


def _check_comparisons(
    comparisons: Mapping[str, Sequence[str]] | None, names: list[str], references: Sequence[str],
    baseline: str | None,
) -> list[tuple[str, list[str], str | None]]:
    """Return ``(heading, compared series, baseline)`` for each question asked."""
    if unknown := sorted(set(references) - set(names)):
        raise ValueError(f"unknown reference series {unknown}")
    if comparisons is None:
        models = [name for name in names if name not in references]
        if not models:
            raise ValueError("at least one series must be a model, not a reference")
        return [("", models, baseline)]
    if baseline is not None:
        raise ValueError("with comparisons, the first series of each one is its baseline")
    if not comparisons:
        raise ValueError("comparisons must not be empty")
    result = []
    for heading, members in comparisons.items():
        members = list(members)
        if len(set(members)) < 2 or len(set(members)) != len(members):
            raise ValueError(f"comparison {heading!r} needs at least two different series")
        if unknown := sorted(set(members) - set(names)):
            raise ValueError(f"comparison {heading!r} has unknown series {unknown}")
        if clash := sorted(set(members) & set(references)):
            raise ValueError(f"comparison {heading!r} includes references {clash}")
        result.append((heading, members, members[0]))
    return result


def write_cross_validation_report(
    report: CrossValidationReport,
    path: str | Path,
    *,
    references: Sequence[str] = (),
    baseline: str | None = None,
    comparisons: Mapping[str, Sequence[str]] | None = None,
    negligible: Mapping[str, float] | None = None,
    title: str = "Synthetic Data Quality Comparison",
    skip_perfect: bool = False,
    preview_path: str | Path | None = None,
) -> Path:
    """Write a PDF that leads with the biggest differences between series.

    A series is whatever you saved samples for: a model, or one model with one
    setting, such as a column order or a preprocessing choice. Every series is
    compared unless named in ``references``, such as a true-process baseline.
    References are shown beside the others but never affect any ordering.

    To ask separate questions, pass ``comparisons``, mapping a heading to two or
    more series, for example ``{"Does the indicator help?": ["v2, no indicator",
    "v2"]}``. Each one gets its own summary page and plots, ordered by its own
    differences. Vary one thing within a comparison, so a difference has one
    explanation. The first series listed is its baseline. Without
    ``comparisons``, all series that are not references form a single one.
    Asking many questions makes it more likely that some difference looks large
    by chance.

    The report also plots each column's target and generated distributions, drawn
    over each other with all splits and runs pooled, after the summary tables.

    The first pages are two tables, one for overall scores and one for detailed
    gaps. The error of a series is its distance from the ideal value. Each row
    compares the lowest and highest average error, shows their difference, and
    is ordered by that difference as a share of the higher error. The order does
    not show which difference matters most, since measures have different units.
    No difference is called too small by default. To say what is too small for
    your use, pass ``negligible``, mapping a measure to the smallest difference
    in its average error that matters, in its own units. Keys are score names,
    such as ``"marginal.num_ks"``, or ``"table.field"`` for detailed gaps, such
    as ``"spikes.mass_gap"``. Rows with a smaller difference are marked and
    listed last. Fold wins and ties are counted for the compared pair. Errors in
    detailed gaps are measured for each run before averaging, so runs that err in
    opposite directions do not cancel. Splits that no compared series can be
    scored on are left out of that row and its plot, which say how many remain. A
    series that alone lacks a score on a split has no finite average and counts
    as the worst. With more than two series, the
    extremes are likely to differ more. This is not a significance test. Plots
    follow the same order. Default y-axis ranges depend on what each measure is,
    and affect only how it is drawn.

    Small dots are single folds, averaged over generator seeds, and the diamond
    is their mean. There are no error bars: folds reuse rows, so a bar would be
    easy to read as an uncertainty range. Set ``baseline`` to add per-fold
    differences in the overall scores from that series. Raw generated values are
    left out, since each fold has its own target. ``skip_perfect`` omits plots
    that are ideal in every fold and run. ``preview_path`` also saves the first
    page as an image.
    """
    pdf_pages, _ = require_matplotlib()
    everything = list(next(iter(report.folds.values())).reports)
    questions = _check_comparisons(comparisons, everything, references, baseline)
    limits = _check_limits(negligible, report)

    # A series keeps its colour on every page.
    colors = {name: COLORS[index % len(COLORS)] for index, name in enumerate(everything)}
    header = _header(report)
    notes: list[str] = []
    destination = Path(path)
    with pdf_pages(destination, metadata={"Title": title}) as pdf:
        pages = []
        for heading, models, base in questions:
            names = [name for name in everything if name in models or name in references]
            if heading:
                # List the series as the caller did, so the baseline comes first.
                names = [*models, *(name for name in everything if name in references)]
            pages += _write_question(
                pdf, report, title, heading, header, names, models, base, colors,
                notes, skip_perfect, limits,
            )
        if preview_path is not None and pages:
            pages[0].savefig(preview_path, dpi=108, facecolor=PAPER)
        write_note_pages(pdf, list(dict.fromkeys(notes)))
    return destination


def _write_question(
    pdf, report: CrossValidationReport, title: str, heading: str, header: str,
    names: list[str], models: list[str], baseline: str | None,
    colors: dict[str, str], notes: list[str], skip_perfect: bool, limits: Mapping[str, float],
) -> list:
    """The summary page and plots for one comparison."""
    found: list[str] = []
    def with_limits(metrics: list[_Metric]) -> list[_Metric]:
        return [replace(metric, limit=limits.get(metric.key, 0.0)) for metric in metrics]

    scores = _ordered(with_limits(_score_metrics(report, names, found, skip_perfect)), models)
    gaps = _ordered(with_limits(_gap_metrics(report, names, found, skip_perfect)), models)
    total = len(report.folds)
    sections = [_Section("Overall scores", names, _charts(scores, total))]
    if baseline is not None:
        if all(fold.coverage is not None for fold in report.folds.values()):
            coverage = report.paired_coverage(baseline)
            coverage = coverage[coverage.generator.isin(models)].rename(
                columns={"generator": "_generator", "seed": "_seed"},
            )
            special_detail_notes("matched_metric_coverage", coverage, found)
        # Each pair gets its own axes, so a large difference cannot flatten a small one.
        sections += [
            _paired_section(report, scores, other, baseline, found)
            for other in models if other != baseline
        ]
    sections.append(_Section(
        "Detailed gaps between generated and target data", names, _charts(gaps, total),
        "Dots average signed gaps over runs. Errors and wins use each run's distance from perfect.",
    ))
    prefix = f"{heading}: " if heading else ""
    notes.extend(prefix + note for note in found)

    pages = []
    if len(models) > 1:
        subject = heading or "Where the models differ most"
        # One table per kind, so overall scores are not mixed with detailed gaps.
        for kind, ordered in (("overall scores", scores), ("detailed gaps", gaps)):
            listed = [item for item in ordered if item[1] and item[0].summarize]
            if not listed:
                continue
            ranked = [item for item in listed if not item[1].identical]
            summary = _summary_figure(
                title, f"{subject}: {kind}", header, ranked, len(listed) - len(ranked),
                names, models, colors, total,
            )
            pdf.savefig(summary)
            pages.append(summary)
    legend = _legend(report)
    width = max(11.7, 2.2 * len(names))
    tables = pooled_tables(list(report.folds.values()), names, report.target_label)
    pages += write_distribution_pages(
        pdf, title,
        f"{prefix}Distributions of each column\n{header}\n"
        f"All splits and runs are pooled here, while scores are computed split by split. "
        f"Black: {report.target_label.lower()}.",
        tables, colors, width,
    )
    for section in sections:
        pages += write_grid_pages(
            pdf, title, "\n".join(filter(None, (prefix + section.title, header, legend, section.caveat))),
            section.charts,
            lambda ax, chart, series=section.series: _plot_folds(ax, chart, series, colors),
            width,
        )
    return pages
