"""Numbers behind the repeated-split report: per-model gaps, ordering and the metrics each chart draws."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .._evaluate import CrossValidationReport
from .._results import SCORES, summarize_folds
from ._shared import (
    ROW_KEYS,
    SPECIAL_DETAIL_TABLES,
    SPIKE_ROLE_FIELDS,
    Chart,
    Line,
    all_ideal,
    column_spreads,
    field_note,
    field_spec,
    field_title,
    gap_span,
    label,
    row_context,
    score_note,
    score_span,
    score_title,
    special_detail_notes,
)

# Fold scatter panels for these are replaced by diverging bar fidelity pages.
_SPIKE_DIVERGING_FIELDS = frozenset({"mass_gap", "smear_gap", "retention"})


_SCORE_CAVEATS = {
    "per_input.crps": "Even a perfect model scores above 0",
    "per_input.brier": "Even a perfect model scores above 0",
    "per_input.atom_error": "Even a perfect model scores above 0",
    "per_input.energy": "A correct stochastic model can score above 0",
    "per_input.variogram": "Finite-draw correction can yield negative estimates",
}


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
        if 0 < self.percent < 0.01:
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
    family: str = ""  # detail table, such as "spikes"
    bundle: str = ""  # shared context within a family, such as "payout exactly 0"


def _scorable(errors: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Drop the splits that none of the compared models can be scored on.

    A split where only some of them lack a value stays, and counts against those.
    """
    shown = errors.loc[errors["generator"].isin(models) & errors["value"].notna()]
    usable = pd.MultiIndex.from_frame(shown[["repeat", "fold"]])
    return errors[pd.MultiIndex.from_frame(errors[["repeat", "fold"]]).isin(usable)]


def _model_gap(
    errors: pd.DataFrame,
    models: Sequence[str],
    limit: float = 0.0,
) -> _ModelGap | None:
    """Compare the models with the lowest and highest average error, fold by fold."""
    errors = _scorable(errors, models)
    if errors.empty:
        return None
    wide = errors.pivot(index=["repeat", "fold"], columns="generator", values="value")
    wide = wide.reindex(columns=pd.unique(errors["generator"]).tolist())
    # Averaged like the plot mean marks. The long form keeps a missing split as NaN.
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
        percent,
        better,
        worse,
        means,
        int((a < b)[~same].sum()),
        int((b < a)[~same].sum()),
        int(a.size),
        pair,
        missing,
        difference,
        negligible=bool(difference < limit),
        splits=len(wide),
    )


def _ordered(metrics: list[_Metric], models: Sequence[str]) -> list[tuple[_Metric, _ModelGap | None]]:
    """Largest percentage difference first, then those under the caller's limits.

    References do not count. Each plot shows the same splits as its table row.
    """
    paired = []
    for metric in metrics:
        if metric.key == "per_input.variogram":
            # The unbiased estimate can be signed. Percent distance from
            # zero would misrepresent differences between models.
            paired.append((metric, None))
            continue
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


def _distance(points: pd.DataFrame, ideal: float) -> pd.DataFrame:
    return points.assign(value=(points["value"] - ideal).abs())


def _run_average(rows: pd.DataFrame, field: str) -> pd.DataFrame:
    """Average a diagnostic over the runs of each series and split."""
    return (
        rows.groupby(["_generator", "repeat", "fold"], sort=False)[field]
        .agg(lambda v: v.to_numpy(dtype=float).mean())
        .reset_index()
        .rename(columns={"_generator": "generator", field: "value"})
    )


def _score_metrics(
    report: CrossValidationReport,
    names: Sequence[str],
    notes: list[str],
    skip_perfect: bool,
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
            note = score_note(name, caveat=_SCORE_CAVEATS.get(name, ""))
            chart = Chart(
                score_title(name, score.better),
                note,
                points,
                min_span=score_span(name),
                highest=score.bounds[1],
            )
            metrics.append(_Metric(chart, _distance(points, score.ideal), label(name), key=name))
    return metrics


def _gap_metrics(
    report: CrossValidationReport,
    names: Sequence[str],
    notes: list[str],
    skip_perfect: bool,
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
                            frame.assign(
                                _generator=generator,
                                repeat=repeat,
                                fold=fold,
                                **({"_seed": seed} if name in SPECIAL_DETAIL_TABLES else {}),
                            )
                        )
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
        fields = {field: spec for field in table.columns if (spec := field_spec(field, name)).show_ideal}
        if not fields:
            continue
        for key, rows in table.groupby(keys if len(keys) > 1 else keys[0], dropna=False, sort=False):
            context = row_context(name, key)
            for field, spec in fields.items():
                title = field_title(name, field, report.target)
                # Spike role plots carry the atom in the title so the family stays readable.
                shown = f"{title} · {context}" if name == "spikes" and field in SPIKE_ROLE_FIELDS else title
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
                note = field_note(context, field, spec, table=name)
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
                    shown,
                    note,
                    points,
                    Line("Perfect", spec.ideal, measured=False),
                    spec.scale,
                    min_span=gap_span(name, field, column, spreads),
                    include=(finite.min(), finite.max()) if len(finite) else (),
                )
                # Spike mass/smear/retention appear on fidelity pages, not the summary table
                # or fold grids. Retention also restates mass_gap as a ratio.
                metrics.append(
                    _Metric(
                        chart,
                        distances,
                        f"{title}: {context}",
                        summarize=not (name == "spikes" and field in _SPIKE_DIVERGING_FIELDS),
                        key=f"{name}.{field}",
                        family=name,
                        bundle=str(context),
                    )
                )
    return metrics


def _spike_fold_metric(metric: _Metric) -> bool:
    """True for spike fold-scatter panels replaced by diverging bars."""
    field = metric.key.rsplit(".", 1)[-1] if metric.key else ""
    return metric.family == "spikes" and field in _SPIKE_DIVERGING_FIELDS


def _relative_metric_rows(
    scores: list[tuple[_Metric, _ModelGap | None]],
    left: str,
    right: str,
) -> tuple[list[str], list[float], list[float]]:
    """Up to eight comparable metrics for the two-model relative chart."""
    metrics: list[str] = []
    left_vals: list[float] = []
    right_vals: list[float] = []
    for metric, gap in scores:
        if gap is None or not metric.summarize or gap.identical:
            continue
        if left not in gap.errors or right not in gap.errors:
            continue
        a, b = gap.errors[left], gap.errors[right]
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        # chart.title keeps the ↓/↑ direction marker from score_title.
        metrics.append(metric.chart.title)
        left_vals.append(float(a))
        right_vals.append(float(b))
        if len(metrics) >= 8:
            break
    return metrics, left_vals, right_vals
