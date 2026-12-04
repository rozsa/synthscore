"""Names, wording and scales of the scores: labels, units, score meanings and how each is drawn."""

from __future__ import annotations

from dataclasses import dataclass, replace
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
    "brier": "Per-Input Brier",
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
            "brier",
            "mean_distance_steps",
            "num_num_spearman_mae",
            "cat_cat_cramers_v_mae",
            "num_cat_eta_mae",
        ),
        _RELATIVE,
    ),
    "cat_coverage": 1.0,  # a fraction where 1 is perfect, so show all of it
    "level_coverage": 1.0,
    "energy": _RELATIVE,
    "variogram": _RELATIVE,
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
    "brier": (
        "How well each input's generated categories predict its own outcome, "
        "1 = no better than the training class rates"
    ),
    "energy": "How well the jointly generated numeric values predict each input's outcomes",
    "variogram": "Error in the predicted differences between pairs of numeric columns",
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
