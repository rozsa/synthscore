"""Labels, field rules and page layout shared by the PDF reports."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from textwrap import wrap
from typing import NamedTuple

import numpy as np
import pandas as pd

# {ref} is "Holdout" or "Target", depending on what the scores compare against.
LABELS = {
    "num_ks": "Numeric KS Distance", "ks": "KS Distance", "ks_cutoff": "KS Screening Cutoff",
    "num_wasserstein": "Normalized Wasserstein Distance", "wasserstein": "Normalized Wasserstein Distance",
    "num_mean_shift": "Normalized Mean Shift", "mean_shift": "Normalized Mean Shift",
    "num_std_gap": "Standard Deviation Gap", "std_gap": "Standard Deviation Gap",
    "num_iqr_gap": "IQR Gap", "num_tail_gap": "Tail Range Gap", "tail_gap": "Tail Range Gap",
    "cat_tvd": "Categorical TVD", "cat_coverage": "Category Coverage",
    "cat_entropy_gap": "Categorical Entropy Gap", "cat_novel_mass": "Novel Category Mass",
    "num_num_spearman_mae": "Spearman Correlation Error",
    "cat_cat_cramers_v_mae": "Cramér's V Error", "num_cat_eta_mae": "Correlation Ratio Error",
    "exact_excess": "Exact Copy Excess", "near_excess": "Near-Copy Excess",
    "synth_exact_share": "Generated Exact Copy Share", "synth_near_share": "Generated Near-Copy Share",
    "holdout_exact_share": "Holdout Exact Copy Share", "holdout_near_share": "Holdout Near-Copy Share",
    "near_cutoff": "Near-Copy Distance Cutoff", "distance_ratio": "Distance to Training Ratio",
    "n_synth_scored": "Generated Rows Checked",
    "n_holdout_scored": "Holdout Rows Checked",
    "crps": "Per-Input CRPS", "atom_error": "Per-Input Spike Rate Error",
    "pair_tvd": "Pairwise TVD", "n_valid_real": "{count}",
    "n_valid_synth": "Observed Generated Count", "mass_gap": "Spike Share Gap",
    "real_mass": "{ref} Frequency", "synth_mass": "Generated Frequency",
    "reference_mass": "Training Frequency",
    "real": "{ref} Value", "synth": "Generated Value",
    "mean_real": "{ref} Mean", "mean_synth": "Generated Mean",
    "sd_real": "{ref} Standard Deviation", "sd_synth": "Generated Standard Deviation",
    "log_std_ratio": "Log Standard Deviation Ratio",
    "real_smear": "{ref} Nearby Frequency", "synth_smear": "Generated Nearby Frequency",
    "smear_gap": "Near-Spike Share Gap", "real_leakage": "{ref} Leakage",
    "synth_leakage": "Generated Leakage", "leakage_gap": "Leakage Gap",
}
_TARGET_WORDS = {
    "holdout": {"ref": "Holdout", "count": "Observed Holdout Count"},
    "true_process": {"ref": "Target", "count": "Target Row Count"},
}
_ACRONYMS = {"ks": "KS", "tvd": "TVD", "iqr": "IQR", "sd": "SD"}
ROW_KEYS = {
    "numerical": ["column"], "categorical": ["column"], "pairs": ["a", "b"],
    "strong_summary": ["kind"], "checks": ["column"], "groups": ["numerical", "categorical", "category"],
    "quantiles": ["column", "quantile"], "tails": ["column", "side", "quantile"],
    "asymmetry": ["column"], "spikes": ["column", "atom"], "grids": ["column"],
    "copies": ["compared"],
}
COLORS = (
    "#246F78", "#AD5837", "#68706A", "#575897", "#8A642C",
    "#2F6DB5", "#9C3D6B", "#4F7A28", "#B07A10", "#5A4A42",
)
PAPER, INK, MUTED = "#FAFAF6", "#162E32", "#526266"


@dataclass(frozen=True)
class Field:
    """How the reports treat one diagnostic field.

    A field with a ``judgement`` has a known ``ideal``. A generated field with a
    ``holdout`` partner can show that partner's value as a line. ``scale`` is the
    y-axis rule used by :func:`set_y_scale`.
    """

    judgement: str | None = None
    ideal: float = 0.0
    scale: str = "zero"
    show_ideal: bool = False
    holdout: str | None = None


# Default y-axis ranges, chosen by the kind of quantity measured. They only stop
# a tiny value from being stretched to fill a plot. They say nothing about which
# differences matter, and never affect the order of plots.
_SHARE = .05  # shares of rows, and distances on a 0 to 1 scale
_RELATIVE = .1  # standard deviation units, grid steps and association errors
# Smallest top of each overall score's axis, which starts at 0.
SCORE_SPAN = {
    **dict.fromkeys((
        "num_ks", "num_std_gap", "num_iqr_gap", "num_tail_gap", "cat_tvd", "cat_entropy_gap",
        "cat_novel_mass", "missing_rate_gap", "pair_tvd", "atom_error", "off_grid_rate",
        "exact_excess", "near_excess",
    ), _SHARE),
    **dict.fromkeys((
        "num_wasserstein", "num_mean_shift", "crps", "mean_distance_steps",
        "num_num_spearman_mae", "cat_cat_cramers_v_mae", "num_cat_eta_mae",
    ), _RELATIVE),
    "cat_coverage": 1.0,  # a fraction where 1 is perfect, so show all of it
}
# Smallest half-range of each gap's axis, centred on its ideal.
MIN_SPAN = {
    **dict.fromkeys((
        ("spikes", "mass_gap"), ("spikes", "smear_gap"), ("spikes", "leakage_gap"), ("tails", "gap"),
        ("groups", "lower_tail_gap"), ("groups", "upper_tail_gap"),
    ), _SHARE),
    ("spikes", "retention"): .2, ("asymmetry", "gap"): _RELATIVE,
    ("numerical", "log_std_ratio"): _RELATIVE,
}
# Gaps in a column's own units are drawn against that column's spread instead.
_COLUMN_UNIT_GAPS = {("quantiles", "gap"), ("groups", "median_gap"), ("groups", "iqr_gap")}


def score_span(name: str) -> float:
    return SCORE_SPAN.get(name.rsplit(".", 1)[-1].removesuffix("_strong"), 0.0)


def gap_span(table: str, field: str, column: object, spreads: dict) -> float:
    """``spreads`` maps each numerical column to its standard deviation."""
    if (table, field) in _COLUMN_UNIT_GAPS:
        spread = spreads.get(column, np.nan)
        return _RELATIVE * spread if np.isfinite(spread) else 0.0
    return MIN_SPAN.get((table, field), 0.0)


def column_spreads(numerical: list[pd.DataFrame]) -> dict:
    """The comparison table's standard deviation for each numerical column."""
    tables = [table for table in numerical if "sd_real" in table]
    if not tables:
        return {}
    return pd.concat(tables).groupby("column")["sd_real"].mean().to_dict()


# What each overall score measures, in everyday words.
SCORE_MEANINGS = {
    "num_wasserstein": "How far values must move to match the target, relative to its spread",
    "num_ks": "Biggest gap between the shares of rows below any given value",
    "num_mean_shift": "Difference between the averages, relative to the target's spread",
    "num_std_gap": "How different the spreads are (standard deviations)",
    "num_iqr_gap": "How different the spreads of the middle half of values are",
    "num_tail_gap": "How different the ranges from the 1st to the 99th percentile are",
    "cat_tvd": "Share of rows that would need another category to match the target",
    "cat_coverage": "Share of the target's categories that were generated",
    "cat_entropy_gap": "How different the variety of categories is",
    "cat_novel_mass": "Share of generated rows with a category the target never has",
    "missing_rate_gap": "Difference in the share of missing values",
    "num_num_spearman_mae": "Error in how pairs of numeric columns move together",
    "cat_cat_cramers_v_mae": "Error in how strongly pairs of category columns are linked",
    "num_cat_eta_mae": "Error in how strongly numbers depend on categories",
    "pair_tvd": "Share of rows that would need to change to match pairs of columns",
    "off_grid_rate": "Share of values that are not on the allowed number grid",
    "mean_distance_steps": "Average distance from the allowed number grid, in grid steps",
    "crps": "How well each input's generated values predict its own outcomes",
    "atom_error": "Error in each input's chance of an exact, often repeated value",
    "exact_excess": "Extra rows identical to training rows, compared with held-out rows",
    "near_excess": "Extra rows very close to training rows, compared with held-out rows",
}

_DIRECTION_ARROW = {"lower": "↓", "higher": "↑"}
_LOWER = Field(_DIRECTION_ARROW["lower"])
_SIGNED = Field("Closer to zero is better", scale="signed", show_ideal=True)
# A position on the data's own axis, where zero has no special meaning. Spreads
# count too, because a zero baseline would flatten their holdout comparison.
_LOCATION = Field(scale="data")
FIELDS = {
    # Errors, where lower is better.
    **dict.fromkeys((
        "ks", "wasserstein", "mean_shift", "std_gap", "iqr_gap", "tail_gap", "tvd",
        "entropy_gap", "novel_mass", "abs_diff", "pair_tvd", "missing_rate_gap",
        "synth_mean_distance_steps",
    ), _LOWER),
    # Signed gaps.
    **dict.fromkeys((
        "gap", "mass_gap", "smear_gap", "leakage_gap", "log_std_ratio",
        "median_gap", "lower_tail_gap", "upper_tail_gap",
    ), _SIGNED),
    "coverage": Field(_DIRECTION_ARROW["higher"], ideal=1.0),
    "retention": Field("Closer to 1 is better", ideal=1.0, scale="ratio", show_ideal=True),
    # Positions without a generated and holdout pair.
    **dict.fromkeys((
        "real", "mean_real", "sd_real", "real_median", "real_iqr",
        "cutoff", "lower_cutoff", "upper_cutoff", "origin",
    ), _LOCATION),
    # Generated fields and their holdout partners. Row counts are not paired,
    # because the two tables can have very different sizes.
    **{
        generated: replace(_LOCATION, holdout=holdout)
        for generated, holdout in (
            ("synth", "real"), ("mean_synth", "mean_real"), ("sd_synth", "sd_real"),
            ("synth_median", "real_median"), ("synth_iqr", "real_iqr"),
        )
    },
    **{
        f"synth_{name}": Field(holdout=f"real_{name}")
        for name in ("mass", "smear", "leakage", "lower_mass", "upper_mass")
    },
    **{f"synth_{kind}_share": Field(holdout=f"holdout_{kind}_share") for kind in ("exact", "near")},
    "entropy_synth": Field(holdout="entropy_real"),
    "n_categories_synth": Field(holdout="n_categories_real"),
    **{
        f"synth_{name}": replace(_LOWER, holdout=f"real_{name}")
        for name in ("off_grid_rate", "mean_distance")
    },
}


class Line(NamedTuple):
    """A horizontal line. Measured lines are dashed, fixed ideals are dotted."""

    label: str
    level: float
    measured: bool


def field_spec(field: str, table: str) -> Field:
    # In the groups table, iqr_gap is signed (synthetic minus real).
    if (table, field) == ("groups", "iqr_gap"):
        return _SIGNED
    return FIELDS.get(field, Field())


def target_noun(target: str) -> str:
    """The word for the comparison table, for use inside a sentence."""
    return _TARGET_WORDS[target]["ref"].lower()


def label(name: str, target: str = "holdout") -> str:
    field = name.rsplit(".", 1)[-1]
    base = field.removesuffix("_strong")
    if base in LABELS:
        text = LABELS[base].format(**_TARGET_WORDS[target])
    else:
        text = " ".join(_ACRONYMS.get(word, word.title()) for word in base.split("_"))
    return text + " (Strong Pairs)" if field != base else text


# ---- wording used by both reports -----------------------------------------
_GAP_TITLES = {"quantiles": "Percentile Gap", "tails": "Tail Share Gap"}


def field_title(table: str, field: str, target: str = "holdout") -> str:
    if field == "gap":
        return _GAP_TITLES.get(table, f"{label(table)} Gap")
    if (table, field) == ("pairs", "abs_diff"):
        return f"Association Gap ({_DIRECTION_ARROW['lower']})"
    title = label(field, target)
    arrow = field_spec(field, table).judgement
    return f"{title} ({arrow})" if arrow in _DIRECTION_ARROW.values() else title


def _percentile(level: float) -> str:
    if level == .5:
        return "median"
    number = round(100 * level, 6)
    suffix = "th"
    if number == int(number) and int(number) % 100 not in (11, 12, 13):
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(int(number) % 10, "th")
    return f"{number:g}{suffix} percentile"


def row_context(table: str, key: object) -> str:
    """Say in words which column, value or percentile a diagnostic row is about."""
    if table == "groups":
        numerical, categorical, category = key
        return f"{numerical} where {categorical} = {category}"
    if table == "spikes":
        column, atom = key
        return f"{column} exactly {atom:,.6g}"
    if table == "quantiles":
        column, level = key
        return f"{column}, {_percentile(level)}"
    if table == "tails":
        column, side, level = key
        direction = "below" if side == "lower" else "above"
        return f"{column}, share {direction} the training {_percentile(level)}"
    return " / ".join(str(value) for value in key) if isinstance(key, tuple) else str(key)


def field_note(context: str, field: str, spec: Field) -> str:
    """What a diagnostic plot is about, and how to read it."""
    if spec.judgement is None or (spec.judgement in _DIRECTION_ARROW.values() and field != "abs_diff"):
        return context
    if field == "retention":
        reading = "Share kept, compared with the target: 1 is perfect"
    elif field == "log_std_ratio":
        reading = "0 is perfect. Above: spread too wide. Below: too narrow"
    elif field == "abs_diff":
        reading = "Absolute difference between the two association values"
    elif spec.show_ideal:
        reading = f"{spec.ideal:g} is perfect. Above: generated too high. Below: too low"
    else:
        reading = spec.judgement
    return f"{context}. {reading}"


def score_title(name: str, direction: str) -> str:
    return f"{label(name)} ({_DIRECTION_ARROW[direction]})"


def score_note(name: str, *, caveat: str = "") -> str:
    """What an overall score measures."""
    meaning = SCORE_MEANINGS.get(name.rsplit(".", 1)[-1].removesuffix("_strong"))
    return "\n".join(filter(None, (meaning, caveat)))


def set_y_scale(
    ax, values: list[float], scale: str, *, min_span: float = 0.0, highest: float = np.inf,
) -> None:
    """Set limits and ticks, leaving room above the points for their labels.

    ``signed`` is centred on 0 and ``ratio`` on 1, both ideals. ``zero`` starts
    at 0 when no value is negative, for errors, frequencies and counts. ``data``
    follows the values. ``min_span`` is the smallest half-range of a centred axis,
    or the smallest top of a ``zero`` axis, so that a negligible difference is
    not stretched to fill the plot. No tick is drawn above ``highest``, the
    largest value the quantity can take.
    """
    from matplotlib.ticker import MaxNLocator

    low, high = (min(values), max(values)) if values else (0.0, 0.0)
    lowest_tick = -np.inf
    if scale in ("signed", "ratio"):
        centre = 1.0 if scale == "ratio" else 0.0
        reach = max(abs(low - centre), abs(high - centre))
        half = max(1.5 * reach, min_span) or 1.0
        bottom, top = centre - half, centre + half
        if scale == "ratio":
            # A ratio cannot be negative. The margin keeps markers at zero whole.
            bottom, lowest_tick = max(bottom, -.05), 0.0
    elif scale == "zero" and low >= 0:
        top = max(1.35 * high, min_span) or 1.0
        # Space below zero keeps markers at zero whole. It gets no ticks.
        bottom, lowest_tick = -.08 * top, 0.0
    else:
        span = high - low
        # Nearly constant values would otherwise be zoomed in to rounding noise.
        if span <= 1e-9 * max(abs(low), abs(high)):
            span = .1 * abs(high) or 1.0
        bottom, top = low - .2 * span, high + .35 * span
        if low >= 0:
            bottom, lowest_tick = max(bottom, -.08 * top), 0.0
    ax.set_ylim(bottom, top)
    start = max(bottom, lowest_tick)
    ticks = MaxNLocator(4).tick_values(start, min(top, highest))
    ax.set_yticks([tick for tick in ticks if start <= tick <= min(top, highest)])
    ax.ticklabel_format(axis="y", useOffset=False)


def wrapped_lines(note: str) -> int:
    return sum(len(wrap(part, 74)) for part in note.split("\n"))


def style_axis(ax, title: str, note: str, line: Line | None) -> None:
    lines = 1 + wrapped_lines(note)
    ax.set_title("\n".join(wrap(title, 48)), loc="left", weight="bold", fontsize=11, pad=max(24, 11 * lines))
    wrapped = "\n".join(line for part in note.split("\n") for line in wrap(part, 74))
    ax.text(0, 1.02, wrapped, transform=ax.transAxes, fontsize=8, color=MUTED, linespacing=1.3)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, labelsize=8)
    ax.grid(axis="y", color="#DFE6E2", lw=.7)
    ax.set_axisbelow(True)
    if line is not None:
        ax.axhline(line.level, color=MUTED, lw=1, ls="--" if line.measured else ":", zorder=1)
        # The label sits past the right edge so it cannot cover a point's value.
        ax.annotate(f"{line.label}\n{line.level:.3g}", (1, line.level),
                    xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=7, color=MUTED)


def require_matplotlib():
    try:
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.figure import Figure
    except ImportError as error:
        raise ImportError("PDF export requires the 'reporting' extra") from error
    return PdfPages, Figure


def write_grid_pages(
    pdf, title: str, subtitle: str, items: list, draw: Callable, width: float, *,
    rows: int = 3, finish: Callable | None = None,
) -> list:
    """Draw items two to a row and return the figures.

    ``finish`` can add to each figure before it is saved.
    """
    _, figure_type = require_matplotlib()
    # A tall subtitle needs the plots to start lower.
    tall = subtitle.count("\n") >= 2
    figures = []
    bottom = .055 if tall else .10
    hspace = 1.45 if tall else 1.19
    if rows < 3:
        # Fewer, taller plots leave room below them.
        bottom, hspace = .14, .62
    for start in range(0, len(items), 2 * rows):
        figure = figure_type(figsize=(width, 8.3), facecolor=PAPER)
        figure.text(.07, .955, title, size=20, weight="bold", color=INK)
        figure.text(.07, .885 if tall else .89, subtitle, color=MUTED, size=9.5,
                    linespacing=1.45, va="center" if tall else "baseline")
        grid = figure.add_gridspec(rows, 2, left=.09, right=.93, top=.70 if tall else .783,
                                   bottom=bottom, hspace=hspace, wspace=.22 if rows < 3 else .30)
        for slot, item in enumerate(items[start:start + 2 * rows]):
            draw(figure.add_subplot(grid[slot // 2, slot % 2]), item)
        if finish is not None:
            finish(figure)
        pdf.savefig(figure)
        figures.append(figure)
    return figures


def write_note_pages(pdf, notes: list[str]) -> None:
    _, figure_type = require_matplotlib()
    lines = [line for note in notes for line in wrap(note, 116)]
    for start in range(0, len(lines), 27):
        figure = figure_type(figsize=(11.7, 8.3), facecolor=PAPER)
        figure.text(.07, .93, "What is not plotted, and why", size=23, weight="bold", color=INK)
        for row, line in enumerate(lines[start:start + 27]):
            figure.text(.07, .865 - row * .027, line, size=9, color=INK)
        pdf.savefig(figure)


def separation(means: np.ndarray, spreads: np.ndarray) -> float:
    """How far apart the series are, in units of their typical spread.

    This ranks plots. It is not a significance test, and a small absolute gap
    ranks high when the spread is smaller still. Without any spread estimate,
    the gap is measured relative to the largest value instead.
    """
    means = np.asarray(means, dtype=float)
    if not np.isfinite(means).all():
        # A series that is missing or infinite beside a different one ranks first.
        all_missing = np.isnan(means).all()
        all_equal = bool((means == means[0]).all())
        return 0.0 if all_missing or all_equal else np.inf
    gap, magnitude = np.ptp(means), np.abs(means).max()
    negligible = 1e-9 * magnitude
    if gap <= negligible:
        return 0.0
    spreads = np.asarray(spreads, dtype=float)
    spreads = spreads[np.isfinite(spreads)]
    typical = np.sqrt(np.mean(spreads**2)) if spreads.size else magnitude
    return float(gap / typical) if typical > negligible else np.inf


@dataclass(frozen=True, eq=False)
class Chart:
    """One plot. ``data`` holds the values that the report knows how to draw."""

    title: str
    note: str
    data: pd.DataFrame
    line: Line | None = None
    scale: str = "zero"
    paired: bool = False  # differences from a baseline, which sits at zero
    min_span: float = 0.0  # see set_y_scale
    highest: float = np.inf
    include: tuple[float, ...] = ()  # extra values the y-axis must cover
    wins: Mapping[str, int] = field(default_factory=dict)  # shown under series names


def rank_charts(
    charts: list[Chart], statistics: Callable[[Chart], tuple[np.ndarray, np.ndarray]],
) -> list[Chart]:
    """Order plots by how far apart their series are, largest first.

    ``statistics`` returns each series' mean and spread.
    """
    def gap(chart: Chart) -> float:
        means, spreads = statistics(chart)
        return separation(means, spreads) if len(means) > 1 else 0.0

    return sorted(charts, key=lambda chart: -gap(chart))


def all_ideal(values: pd.Series, ideal: float) -> bool:
    return bool(values.eq(ideal).fillna(False).all())


# Opt-in diagnostics whose metadata or variable partitions are not comparable
# as generic error charts. Full detail remains in MetricReport.details.
SPECIAL_DETAIL_TABLES = {
    "pair_tvd_calibration", "pair_tvd_calibration_summary", "localized_pairs",
    "joint_cells", "numeric_profile_summary", "cdf_profile", "quantile_profile",
    "wasserstein_regions",
    "marginal_coverage", "conditional_coverage", "metric_coverage", "matched_metric_coverage",
}


def _coverage_notes(table: pd.DataFrame, notes: list[str], *, matched: bool) -> None:
    if table.empty:
        return
    keys = ["_generator", "baseline", "metric"] if matched else ["_generator", "metric"]
    count = "n_matched" if matched else "n_valid"
    totals = table.groupby(keys, sort=False)[[count, "n_applicable"]].sum().reset_index()
    exceptions = totals[totals[count] < totals["n_applicable"]]
    heading = "Matched coverage" if matched else "Metric coverage"
    measure = "matched" if matched else "valid"
    if exceptions.empty:
        if totals["n_applicable"].sum():
            notes.append(f"{heading}: complete for all applicable checks.")
        return
    notes.append(f"{heading} shows {measure} / applicable checks across the displayed runs.")
    for row in exceptions.to_dict("records"):
        model = row["_generator"]
        if matched:
            model = f"{model} vs {row['baseline']}"
        notes.append(f"{model} · {row['metric']} · {row[count]}/{row['n_applicable']}")


def special_detail_notes(name, table, notes):
    """Render explicit per-run context; do not average incompatible partitions."""
    if name in {"marginal_coverage", "conditional_coverage"}:
        return
    if name in {"metric_coverage", "matched_metric_coverage"}:
        _coverage_notes(table, notes, matched=name == "matched_metric_coverage")
        return
    if name in {"joint_cells", "cdf_profile", "quantile_profile", "wasserstein_regions"}:
        notes.append(f"{label(name)}: full drill-down available in MetricReport.details; "
                     "not plotted in this PDF (run-specific grids or partitions).")
        return
    if name.startswith("pair_tvd_calibration"):
        notes.append(
            "Pair TVD calibration: descriptive real-reference bootstrap bounds, "
            "not confidence intervals or hypothesis tests. Sparse references can underestimate noise."
        )
    fields = {
        "pair_tvd_calibration": (
            "a",
            "b",
            "raw_tvd",
            "null_mean",
            "null_median",
            "null_lower",
            "null_upper",
            "signed_excess",
            "sparse_reference_warning",
            "status",
            "n_real",
            "n_synth",
            "n_reference",
            "bins",
            "n_resamples",
            "random_state",
            "quantile",
            "method",
            "fit_mode",
            "partition",
        ),
        "pair_tvd_calibration_summary": (
            "group",
            "n_pairs",
            "raw_tvd",
            "null_mean",
            "null_median",
            "null_lower",
            "null_upper",
            "signed_excess",
            "n_sparse_reference_warnings",
            "status",
            "n_real",
            "n_synth",
            "n_reference",
            "n_resamples",
            "random_state",
            "quantile",
            "method",
            "fit_mode",
            "partition",
        ),
        "localized_pairs": (
            "a",
            "b",
            "raw_tvd",
            "partition",
            "n_real",
            "n_synth",
            "n_reference",
            "status",
            "permutation_p",
            "n_permutations",
            "random_state",
            "permutation_assumption",
        ),
        "numeric_profile_summary": (
            "column",
            "raw_w1",
            "normalized_w1",
            "ks",
            "max_ks_at",
            "max_ks_signed",
            "n_valid_real",
            "n_valid_synth",
            "status",
            "scale_status",
        ),
    }[name]
    if name == "localized_pairs" and "permutation_p" in table:
        notes.append("Permutation p-values: unadjusted; valid only for exchangeable evaluation rows "
                     "conditional on the fixed reference. They are not measures of discrepancy magnitude.")
    for row in table.to_dict("records"):
        parts = []
        for key in ("_generator", "_seed", "repeat", "fold", *fields):
            if key in row:
                v = row[key]
                parts.append(f"{key}={v:.5g}" if isinstance(v, float) else f"{key}={v}")
        notes.append(f"{label(name)}: " + "; ".join(parts))
