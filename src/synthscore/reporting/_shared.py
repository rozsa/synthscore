"""Labels, field rules and page layout shared by the PDF reports."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from textwrap import wrap
from typing import NamedTuple

import numpy as np
import pandas as pd

# {ref} is "Holdout" or "Target", depending on what the scores compare against.
LABELS = {
    "num_ks": "Numeric KS Distance",
    "ks": "KS Distance",
    "ks_cutoff": "KS Screening Cutoff",
    "num_wasserstein": "Normalized Wasserstein Distance",
    "wasserstein": "Normalized Wasserstein Distance",
    "num_mean_shift": "Normalized Mean Shift",
    "mean_shift": "Normalized Mean Shift",
    "num_std_gap": "Standard Deviation Gap",
    "std_gap": "Standard Deviation Gap",
    "num_iqr_gap": "IQR Gap",
    "num_tail_gap": "Tail Range Gap",
    "tail_gap": "Tail Range Gap",
    "cat_tvd": "Categorical TVD",
    "cat_coverage": "Category Coverage",
    "cat_entropy_gap": "Categorical Entropy Gap",
    "cat_novel_mass": "Novel Category Mass",
    "num_num_spearman_mae": "Spearman Correlation Error",
    "cat_cat_cramers_v_mae": "Cramér's V Error",
    "num_cat_eta_mae": "Correlation Ratio Error",
    "exact_excess": "Exact Copy Excess",
    "near_excess": "Near-Copy Excess",
    "synth_exact_share": "Generated Exact Copy Share",
    "synth_near_share": "Generated Near-Copy Share",
    "holdout_exact_share": "Holdout Exact Copy Share",
    "holdout_near_share": "Holdout Near-Copy Share",
    "near_cutoff": "Near-Copy Distance Cutoff",
    "distance_ratio": "Distance to Training Ratio",
    "n_synth_scored": "Generated Rows Checked",
    "n_holdout_scored": "Holdout Rows Checked",
    "crps": "Per-Input CRPS",
    "atom_error": "Per-Input Spike Rate Error",
    "pair_tvd": "Pairwise TVD",
    "n_valid_real": "{count}",
    "n_valid_synth": "Observed Generated Count",
    "mass_gap": "Spike frequency gap",
    "real_mass": "{ref} Frequency",
    "synth_mass": "Generated Frequency",
    "reference_mass": "Training Frequency",
    "real": "{ref} Value",
    "synth": "Generated Value",
    "mean_real": "{ref} Mean",
    "mean_synth": "Generated Mean",
    "sd_real": "{ref} Standard Deviation",
    "sd_synth": "Generated Standard Deviation",
    "log_std_ratio": "Log Standard Deviation Ratio",
    "real_smear": "{ref} Nearby Frequency",
    "synth_smear": "Generated Nearby Frequency",
    "smear_gap": "Near-spike frequency gap",
    "real_leakage": "{ref} Leakage",
    "synth_leakage": "Generated Leakage",
    "leakage_gap": "Spike leakage gap",
    "retention": "Spike retention (recovery)",
}
_TARGET_WORDS = {
    "holdout": {"ref": "Holdout", "count": "Observed Holdout Count"},
    "true_process": {"ref": "Target", "count": "Target Row Count"},
}
_ACRONYMS = {"ks": "KS", "tvd": "TVD", "iqr": "IQR", "sd": "SD"}
ROW_KEYS = {
    "numerical": ["column"],
    "categorical": ["column"],
    "pairs": ["a", "b"],
    "strong_summary": ["kind"],
    "checks": ["column"],
    "groups": ["numerical", "categorical", "category"],
    "quantiles": ["column", "quantile"],
    "tails": ["column", "side", "quantile"],
    "asymmetry": ["column"],
    "spikes": ["column", "atom"],
    "grids": ["column"],
    "copies": ["compared"],
}
COLORS = (
    "#1E7C86",
    "#C25A34",
    "#5F6B64",
    "#5656A0",
    "#9A6B24",
    "#2A6FBF",
    "#A83D6F",
    "#4A7F24",
    "#C08512",
    "#5A4A42",
)
PAPER, INK, MUTED, RULE = "#F7F5EF", "#132A2E", "#4E5E62", "#D5DDD8"
PAGE_HEIGHT = 8.3  # uniform PDF page height in inches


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
_SHARE = 0.05  # shares of rows, and distances on a 0 to 1 scale
_RELATIVE = 0.1  # standard deviation units, grid steps and association errors
# Smallest top of each overall score's axis, which starts at 0.
SCORE_SPAN = {
    **dict.fromkeys(
        (
            "num_ks",
            "num_std_gap",
            "num_iqr_gap",
            "num_tail_gap",
            "cat_tvd",
            "cat_entropy_gap",
            "cat_novel_mass",
            "missing_rate_gap",
            "pair_tvd",
            "atom_error",
            "off_grid_rate",
            "exact_excess",
            "near_excess",
            "missed_rate",
            "mean_abs_gap",
            "max_abs_gap",
            "slice_tvd",
            "max_triple_tvd",
            "mean_triple_tvd",
            "max_conditional_tvd",
            "mean_conditional_tvd",
            "max_pair_contrast",
            "ref_max_abs_lambda_gap",
            "ref_mean_abs_lambda_gap",
            "rank_max_abs_lambda_gap",
            "rank_mean_abs_lambda_gap",
        ),
        _SHARE,
    ),
    **dict.fromkeys(
        (
            "num_wasserstein",
            "num_mean_shift",
            "crps",
            "mean_distance_steps",
            "num_num_spearman_mae",
            "cat_cat_cramers_v_mae",
            "num_cat_eta_mae",
        ),
        _RELATIVE,
    ),
    "cat_coverage": 1.0,  # a fraction where 1 is perfect, so show all of it
    "level_coverage": 1.0,
}
# Smallest half-range of each gap's axis, centred on its ideal.
MIN_SPAN = {
    **dict.fromkeys(
        (
            ("spikes", "mass_gap"),
            ("spikes", "smear_gap"),
            ("spikes", "leakage_gap"),
            ("tails", "gap"),
            ("groups", "lower_tail_gap"),
            ("groups", "upper_tail_gap"),
        ),
        _SHARE,
    ),
    ("spikes", "retention"): 0.2,
    ("asymmetry", "gap"): _RELATIVE,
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
    "missed_rate": (
        "Descriptive share of rare categories seen in real evaluation data that are absent from "
        "the generated table"
    ),
    "mean_abs_gap": "Average absolute difference in rare-category frequencies",
    "max_abs_gap": "Largest absolute difference in rare-category frequencies",
    "level_coverage": (
        "Share of rare categories seen in the real evaluation table that appear in the generated "
        "table"
    ),
    "slice_tvd": "Average mismatch of other categories inside rare-category slices",
    "max_triple_tvd": "Largest mismatch among three-way category combinations",
    "mean_triple_tvd": "Average mismatch among three-way category combinations",
    "max_conditional_tvd": "Largest mismatch of one category given the other two",
    "mean_conditional_tvd": "Average mismatch of one category given the other two",
    "max_pair_contrast": (
        "Extra three-way mismatch beyond the worst pairwise projection (not pure "
        "interaction)"
    ),
    "ref_max_abs_lambda_gap": (
        "Largest absolute co-exceedance gap under shared reference thresholds (screen over "
        "q/side/direction)"
    ),
    "ref_mean_abs_lambda_gap": (
        "Average absolute co-exceedance gap under shared reference thresholds (screen over "
        "q/side/direction)"
    ),
    "rank_max_abs_lambda_gap": (
        "Largest absolute co-exceedance gap under side-specific rank thresholds (screen over "
        "q/side/direction)"
    ),
    "rank_mean_abs_lambda_gap": (
        "Average absolute co-exceedance gap under side-specific rank thresholds (screen over "
        "q/side/direction)"
    ),
}

_DIRECTION_ARROW = {"lower": "↓", "higher": "↑"}
_LOWER = Field(_DIRECTION_ARROW["lower"])
_SIGNED = Field("Closer to zero is better", scale="signed", show_ideal=True)
# A position on the data's own axis, where zero has no special meaning. Spreads
# count too, because a zero baseline would flatten their holdout comparison.
_LOCATION = Field(scale="data")
FIELDS = {
    # Errors, where lower is better.
    **dict.fromkeys(
        (
            "ks",
            "wasserstein",
            "mean_shift",
            "std_gap",
            "iqr_gap",
            "tail_gap",
            "tvd",
            "entropy_gap",
            "novel_mass",
            "abs_diff",
            "pair_tvd",
            "missing_rate_gap",
            "synth_mean_distance_steps",
        ),
        _LOWER,
    ),
    # Signed gaps.
    **dict.fromkeys(
        (
            "gap",
            "mass_gap",
            "smear_gap",
            "leakage_gap",
            "log_std_ratio",
            "median_gap",
            "lower_tail_gap",
            "upper_tail_gap",
        ),
        _SIGNED,
    ),
    "coverage": Field(_DIRECTION_ARROW["higher"], ideal=1.0),
    "retention": Field("Closer to 1 is better", ideal=1.0, scale="ratio", show_ideal=True),
    # Positions without a generated and holdout pair.
    **dict.fromkeys(
        (
            "real",
            "mean_real",
            "sd_real",
            "real_median",
            "real_iqr",
            "cutoff",
            "lower_cutoff",
            "upper_cutoff",
            "origin",
        ),
        _LOCATION,
    ),
    # Generated fields and their holdout partners. Row counts are not paired,
    # because the two tables can have very different sizes.
    **{
        generated: replace(_LOCATION, holdout=holdout)
        for generated, holdout in (
            ("synth", "real"),
            ("mean_synth", "mean_real"),
            ("sd_synth", "sd_real"),
            ("synth_median", "real_median"),
            ("synth_iqr", "real_iqr"),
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


# Spike diagnostics are one family: frequency, recovery, near-mass, leakage.
_SPIKE_TITLES = {
    "mass_gap": "Spike frequency gap",
    "retention": "Spike retention (recovery)",
    "smear_gap": "Near-spike frequency gap",
    "leakage_gap": "Spike leakage gap",
}
SPIKE_ROLE_FIELDS = tuple(_SPIKE_TITLES)
SPIKE_FIELD_ORDER = {field: index for index, field in enumerate(SPIKE_ROLE_FIELDS)}
_SPIKE_READINGS = {
    "mass_gap": "Difference in the share at this spike, allowing for tolerance",
    "retention": "Share of the target's mass kept here; 1 is perfect recovery",
    "smear_gap": "Difference in nearby frequency beyond the spike tolerance",
    "leakage_gap": "Difference in the share beyond this floor or cap, allowing for tolerance",
}


def field_title(table: str, field: str, target: str = "holdout") -> str:
    if field == "gap":
        return _GAP_TITLES.get(table, f"{label(table)} Gap")
    if (table, field) == ("pairs", "abs_diff"):
        return f"Association Gap ({_DIRECTION_ARROW['lower']})"
    if table == "spikes" and field in _SPIKE_TITLES:
        title = _SPIKE_TITLES[field]
    else:
        title = label(field, target)
    arrow = field_spec(field, table).judgement
    return f"{title} ({arrow})" if arrow in _DIRECTION_ARROW.values() else title


def _percentile(level: float) -> str:
    if level == 0.5:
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


def field_note(context: str, field: str, spec: Field, *, table: str = "") -> str:
    """What a diagnostic plot is about, and how to read it."""
    if table == "spikes" and field in _SPIKE_READINGS:
        return f"{context}. {_SPIKE_READINGS[field]}"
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
    ax,
    values: list[float],
    scale: str,
    *,
    min_span: float = 0.0,
    highest: float = np.inf,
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
            bottom, lowest_tick = max(bottom, -0.05), 0.0
    elif scale == "zero" and low >= 0:
        top = max(1.35 * high, min_span) or 1.0
        # Space below zero keeps markers at zero whole. It gets no ticks.
        bottom, lowest_tick = -0.08 * top, 0.0
    else:
        span = high - low
        # Nearly constant values would otherwise be zoomed in to rounding noise.
        if span <= 1e-9 * max(abs(low), abs(high)):
            span = 0.1 * abs(high) or 1.0
        bottom, top = low - 0.2 * span, high + 0.35 * span
        if low >= 0:
            bottom, lowest_tick = max(bottom, -0.08 * top), 0.0
    ax.set_ylim(bottom, top)
    start = max(bottom, lowest_tick)
    ticks = MaxNLocator(4).tick_values(start, min(top, highest))
    ax.set_yticks([tick for tick in ticks if start <= tick <= min(top, highest)])
    ax.ticklabel_format(axis="y", useOffset=False)


def style_axis(ax, title: str, note: str, line: Line | None) -> None:
    title_lines = wrap(title, 46) or [title]
    note_lines = [part for chunk in note.split("\n") for part in wrap(chunk, 70)] if note else []
    # Title above the note; pad is in points above the axes.
    pad = 7 + 10 * len(note_lines)
    ax.set_title("\n".join(title_lines), loc="left", weight="bold", fontsize=11, pad=pad)
    if note_lines:
        # Just above the axes, under the title — never into the data area.
        ax.text(
            0,
            1.01,
            "\n".join(note_lines),
            transform=ax.transAxes,
            fontsize=7.5,
            color=MUTED,
            linespacing=1.25,
            va="bottom",
        )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(RULE)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(length=0, labelsize=8, colors=INK)
    ax.grid(axis="y", color=RULE, lw=0.85, alpha=0.9)
    ax.set_facecolor(PAPER)
    ax.set_axisbelow(True)
    if line is not None:
        ax.axhline(line.level, color=MUTED, lw=1.15, ls="--" if line.measured else ":", zorder=1, alpha=0.9)
        # The label sits past the right edge so it cannot cover a point's value.
        ax.annotate(
            f"{line.label}\n{line.level:.3g}",
            (1, line.level),
            xycoords=("axes fraction", "data"),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=7,
            color=MUTED,
        )


def require_matplotlib():
    try:
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.figure import Figure
    except ImportError as error:
        raise ImportError("PDF export requires the 'reporting' extra") from error
    return PdfPages, Figure


def plot_area_top(
    heading: str,
    detail: str = "",
    *,
    floor: float = 0.58,
    ceiling: float = 0.78,
) -> float:
    """Axes top in figure coordinates, below the wrapped masthead text."""
    heading_lines = wrap(heading, 72) or [heading]
    detail_lines = [line for part in detail.split("\n") for line in wrap(part, 118)] if detail else []
    return min(
        ceiling,
        max(floor, 0.945 - 0.028 * len(heading_lines) - 0.022 * len(detail_lines) - 0.05),
    )


def new_page(width: float, report: str, heading: str, detail: str = ""):
    """Create a uniform landscape page with masthead text."""
    _, figure_type = require_matplotlib()
    figure = figure_type(figsize=(width, PAGE_HEIGHT), facecolor=PAPER)
    figure.text(0.07, 0.975, report, size=9, color=MUTED)
    heading_lines = wrap(heading, 72) or [heading]
    figure.text(
        0.07,
        0.945,
        "\n".join(heading_lines),
        size=17,
        weight="bold",
        color=INK,
        linespacing=1.15,
        va="top",
    )
    detail_top = 0.945 - 0.028 * len(heading_lines) - 0.012
    detail_lines = [line for part in detail.split("\n") for line in wrap(part, 118)] if detail else []
    if detail_lines:
        figure.text(
            0.07,
            detail_top,
            "\n".join(detail_lines),
            color=MUTED,
            size=9,
            linespacing=1.35,
            va="top",
        )
    return figure


def _masthead(figure, report: str, heading: str, detail: str = "") -> None:
    """Add the report name, page heading, and detail to an existing figure."""
    # Kept for write_grid_pages, which creates the figure before fitting rows.
    figure.text(0.07, 0.975, report, size=9, color=MUTED)
    heading_lines = wrap(heading, 72) or [heading]
    figure.text(
        0.07,
        0.945,
        "\n".join(heading_lines),
        size=17,
        weight="bold",
        color=INK,
        linespacing=1.15,
        va="top",
    )
    detail_top = 0.945 - 0.028 * len(heading_lines) - 0.012
    detail_lines = [line for part in detail.split("\n") for line in wrap(part, 118)] if detail else []
    if detail_lines:
        figure.text(
            0.07,
            detail_top,
            "\n".join(detail_lines),
            color=MUTED,
            size=9,
            linespacing=1.35,
            va="top",
        )


def _fit_plot_rows(figure, rows: int) -> bool:
    """Reserve space for the actual text above and below each row."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(figure)
    figure.draw_without_rendering()
    renderer = canvas.get_renderer()
    height = figure.bbox.height
    gap = 10 * figure.dpi / 72 / height
    above, below = [], []
    for row in range(rows):
        axes = figure.axes[2 * row : 2 * row + 2]
        bounds = [(ax.bbox, ax.get_tightbbox(renderer)) for ax in axes]
        above.append(max(0.0, *(tight.y1 - box.y1 for box, tight in bounds)) / height)
        below.append(max(0.0, *(box.y0 - tight.y0 for box, tight in bounds)) / height)

    top = min(text.get_window_extent(renderer).y0 for text in figure.texts) / height - gap
    bottom = max((legend.get_window_extent(renderer).y1 / height for legend in figure.legends), default=0.04)
    plot_height = (top - bottom - sum(above) - sum(below) - rows * gap) / rows
    if rows > 1 and plot_height * figure.get_figheight() * 72 < 55:
        return False
    for row in range(rows):
        top -= above[row]
        for ax in figure.axes[2 * row : 2 * row + 2]:
            position = ax.get_position()
            ax.set_position((position.x0, top - plot_height, position.width, plot_height))
        top -= plot_height + below[row] + gap
    return True


def write_grid_pages(
    pdf,
    report: str,
    heading: str,
    detail: str,
    items: list,
    draw: Callable,
    width: float,
    *,
    rows: int = 3,
    finish: Callable | None = None,
) -> list:
    """Draw items two to a row and return the figures.

    ``report`` is the small running name; ``heading`` is the large page title.
    ``finish`` can add to each figure before it is saved. Leftover pages use
    fewer rows; page size stays ``PAGE_HEIGHT`` so slides do not resize.
    """
    _, figure_type = require_matplotlib()
    figures = []
    index = 0
    while index < len(items):
        page_rows = min(rows, max(1, (len(items) - index + 1) // 2))
        while True:
            figure = figure_type(figsize=(width, PAGE_HEIGHT), facecolor=PAPER)
            _masthead(figure, report, heading, detail)
            grid = figure.add_gridspec(page_rows, 2, left=0.08, right=0.94, wspace=0.28)
            batch = items[index : index + 2 * page_rows]
            for slot, item in enumerate(batch):
                cell = grid[0, :] if len(batch) == 1 else grid[slot // 2, slot % 2]
                draw(figure.add_subplot(cell), item)
            if finish is not None:
                finish(figure)
            if _fit_plot_rows(figure, page_rows):
                break
            page_rows -= 1
            if page_rows < 1:
                break
        pdf.savefig(figure)
        figures.append(figure)
        index += len(batch)
    return figures


def _note_sections(
    notes: Sequence[str] | Sequence[tuple[str, Sequence[str]]],
) -> list[tuple[str, list[str]]]:
    """Accept a flat note list or ``(heading, notes)`` groups from comparisons."""
    if not notes:
        return []
    if isinstance(notes[0], str):
        return [("", list(dict.fromkeys(notes)))]  # type: ignore[arg-type]
    sections = []
    for heading, items in notes:  # type: ignore[misc]
        unique = list(dict.fromkeys(items))
        if unique:
            sections.append((str(heading), unique))
    return sections


def write_note_pages(
    pdf,
    notes: Sequence[str] | Sequence[tuple[str, Sequence[str]]],
    report: str = "",
) -> None:
    """List omitted plots. Keep each note whole; print each comparison heading once."""
    sections = _note_sections(notes)
    if not sections:
        return
    _, figure_type = require_matplotlib()
    # Blocks are atomic: a heading, a blank spacer, or one wrapped note.
    blocks: list[tuple[str, list[str]]] = []
    for index, (heading, items) in enumerate(sections):
        if index and heading:
            blocks.append(("blank", [""]))
        if heading:
            blocks.append(("heading", [heading]))
        for note in items:
            blocks.append(("note", wrap(note, 108) or [note]))

    capacity = 24
    start = 0
    while start < len(blocks):
        used, end = 0, start
        while end < len(blocks):
            kind, lines = blocks[end]
            need = 1 if kind == "blank" else len(lines)
            if end > start and used + need > capacity:
                break
            used += need
            end += 1
        if end == start:
            end = start + 1  # one note longer than a page
        # Do not end a page on a bare section heading.
        if end - start >= 2 and blocks[end - 1][0] == "heading":
            end -= 1
        figure = figure_type(figsize=(11.7, 8.3), facecolor=PAPER)
        _masthead(figure, report or "SynthScore", "What is not plotted, and why")
        row = 0
        for kind, lines in blocks[start:end]:
            if kind == "blank":
                row += 1
                continue
            for line in lines:
                y = 0.86 - row * 0.028
                if kind == "heading":
                    figure.text(0.07, y, line, size=10, weight="bold", color=INK)
                else:
                    figure.text(0.07, y, line, size=9, color=MUTED)
                row += 1
        pdf.savefig(figure)
        start = end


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
    paired: bool = False  # paired slope vs ``baseline`` when set
    baseline: str | None = None  # left side of a paired slope plot
    min_span: float = 0.0  # see set_y_scale
    highest: float = np.inf
    include: tuple[float, ...] = ()  # extra values the y-axis must cover
    wins: Mapping[str, int] = field(default_factory=dict)  # shown under series names


def rank_charts(
    charts: list[Chart],
    statistics: Callable[[Chart], tuple[np.ndarray, np.ndarray]],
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
    "pair_tvd_calibration",
    "pair_tvd_calibration_summary",
    "localized_pairs",
    "joint_cells",
    "numeric_profile_summary",
    "cdf_profile",
    "quantile_profile",
    "wasserstein_regions",
    "marginal_coverage",
    "conditional_coverage",
    "joint_coverage",
    "rare_coverage",
    "rare_levels",
    "rare_slices",
    "rare_context",
    "rare_calibration",
    "higher_order_coverage",
    "higher_order_stratum_coverage",
    "higher_order_triples",
    "higher_order_conditionals",
    "higher_order_cells",
    "higher_order_strata",
    "higher_order_target_gaps",
    "higher_order_calibration",
    "joint_tail_coverage",
    "joint_tail_pairs",
    "joint_tail_context",
    "metric_coverage",
    "matched_metric_coverage",
}


def _coverage_notes(table: pd.DataFrame, notes: list[str], *, matched: bool) -> None:
    if table.empty:
        return
    keys = ["_generator", "baseline", "metric"] if matched else ["_generator", "metric"]
    count = "n_matched" if matched else "n_valid"
    mass_col = "matched_mass_fraction" if matched and "matched_mass_fraction" in table.columns else None
    agg = {count: "sum", "n_applicable": "sum"}
    if mass_col is not None:
        agg[mass_col] = "mean"
    totals = table.groupby(keys, sort=False).agg(agg).reset_index()
    exceptions = totals[totals[count] < totals["n_applicable"]]
    heading = "Matched coverage" if matched else "Metric coverage"
    measure = "matched" if matched else "valid"
    if exceptions.empty:
        if totals["n_applicable"].sum():
            notes.append(f"{heading}: complete for all applicable checks.")
        return
    notes.append(f"{heading} shows {measure} / applicable checks across the displayed runs.")
    if mass_col is not None and exceptions[mass_col].notna().any():
        notes.append(
            "Matched mass fractions use preferred real mass pooled across conditioning "
            "directions (absolute mass sum may exceed 1; interpret fractions only)."
        )
    for row in exceptions.to_dict("records"):
        model = row["_generator"]
        if matched:
            model = f"{model} vs {row['baseline']}"
        line = f"{model} · {row['metric']} · {row[count]}/{row['n_applicable']}"
        if mass_col is not None and pd.notna(row.get(mass_col)):
            line += f" · mass {float(row[mass_col]):.2f}"
        notes.append(line)


def special_detail_notes(name, table, notes):
    """Render explicit per-run context; do not average incompatible partitions."""
    if name in {
        "marginal_coverage", "conditional_coverage", "joint_coverage",
        "rare_coverage", "higher_order_coverage", "higher_order_stratum_coverage",
        "rare_levels", "rare_slices", "rare_context",
        "higher_order_triples", "higher_order_conditionals",
        "higher_order_cells", "higher_order_strata", "higher_order_target_gaps",
        "joint_tail_coverage", "joint_tail_pairs", "joint_tail_context",
    }:
        return
    if name in {"rare_calibration", "higher_order_calibration"}:
        notes.append(
            f"{label(name)}: descriptive matched-size null summaries; "
            "not a formal hypothesis test."
        )
        return
    if name in {"metric_coverage", "matched_metric_coverage"}:
        _coverage_notes(table, notes, matched=name == "matched_metric_coverage")
        return
    if name in {"joint_cells", "cdf_profile", "quantile_profile", "wasserstein_regions"}:
        notes.append(
            f"{label(name)}: full drill-down available in MetricReport.details; "
            "not plotted in this PDF (run-specific grids or partitions)."
        )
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
        notes.append(
            "Permutation p-values: unadjusted; valid only for exchangeable evaluation rows "
            "conditional on the fixed reference. They are not measures of discrepancy magnitude."
        )
    for row in table.to_dict("records"):
        parts = []
        for key in ("_generator", "_seed", "repeat", "fold", *fields):
            if key in row:
                v = row[key]
                parts.append(f"{key}={v:.5g}" if isinstance(v, float) else f"{key}={v}")
        notes.append(f"{label(name)}: " + "; ".join(parts))
