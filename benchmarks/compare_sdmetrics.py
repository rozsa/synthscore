"""Run synthscore and SDMetrics' single-table reports on constructed cases.

Reproduces the tables in ``docs/comparison_with_sdmetrics.md``. SDMetrics is not
a synthscore dependency; install it separately (tested with 0.33.1):

    pip install -e . "sdmetrics==0.33.1"
    python benchmarks/compare_sdmetrics.py
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import sdmetrics
from sdmetrics.column_pairs import ContingencySimilarity
from sdmetrics.reports.single_table import DiagnosticReport, QualityReport
from sdmetrics.single_column import (
    BoundaryAdherence,
    KSComplement,
    RangeCoverage,
    StatisticSimilarity,
    TVComplement,
)

import synthscore as ss

N_ROWS = 3000
SCHEMA = ss.TableSchema(numerical=["x", "y", "z"], categorical=["c", "d"])
METADATA = {
    "columns": {
        c: {"sdtype": "numerical" if c in SCHEMA.numerical else "categorical"} for c in SCHEMA.columns
    }
}


def sample_table(rng: np.random.Generator, n: int = N_ROWS) -> pd.DataFrame:
    """The data-generating process: x~y, c~d and z~(c, d) are dependent pairs."""
    c = rng.choice(list("abc"), n, p=[0.5, 0.3, 0.2])
    x = rng.normal(size=n)
    return pd.DataFrame({
        "x": x,
        "y": 0.8 * x + 0.6 * rng.normal(size=n),
        "z": pd.Series(c).map({"a": 0.0, "b": 1.5, "c": -1.5}).to_numpy() + rng.normal(size=n),
        "c": c,
        "d": np.where(rng.random(n) < 0.7, c, "a"),
    })


def failure_cases(real: pd.DataFrame, rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    some, forty = real.copy(), rng.random(len(real)) < 0.4
    some.loc[forty, ["x", "c"]] = np.nan
    return {
        "fresh real sample": sample_table(rng),
        "columns shuffled": pd.DataFrame({c: rng.permutation(real[c].to_numpy()) for c in real}),
        "z -> 3z + 10": real.assign(z=3 * real["z"] + 10),
        "x constant": real.assign(x=0.0),
        "x all missing": real.assign(x=np.nan),
        "x, c 40% missing": some,
    }


def sdmetrics_scores(real: pd.DataFrame, synth: pd.DataFrame) -> dict[str, float]:
    report = QualityReport()
    report.generate(real, synth, METADATA, verbose=False)
    props = report.get_properties().set_index("Property")["Score"]
    pairs = report.get_details("Column Pair Trends")
    return {
        "overall": report.get_score(),
        "column_shapes": props["Column Shapes"],
        "column_pair_trends": props["Column Pair Trends"],
        "pairs_scored": int((pairs["Meets Threshold?"].fillna(False) & pairs["Score"].notna()).sum()),
    }


def synthscore_scores(real: pd.DataFrame, synth: pd.DataFrame) -> dict[str, float]:
    joint = ss.joint.evaluate(real, synth, SCHEMA).scores
    marg = ss.marginal.evaluate(real, synth, SCHEMA).scores
    keys = [
        "joint.pair_tvd", "joint.pair_tvd_strong",
        "joint.num_num_spearman_mae", "joint.num_num_spearman_mae_strong",
        "joint.num_cat_eta_mae_strong", "joint.cat_cat_cramers_v_mae_strong",
        "marginal.num_wasserstein", "marginal.num_ks", "marginal.missing_rate_gap",
    ]
    return {k: {**joint, **marg}[k] for k in keys}


def compare_missing_column_reports(real: pd.DataFrame, all_null: pd.DataFrame) -> None:
    print("\nSDMetrics single-table reports on a missing numeric column")
    for label, synth in (("x all null", all_null), ("x absent", real.drop(columns="x"))):
        quality = QualityReport()
        try:
            quality.generate(real, synth, METADATA, verbose=False)
            quality_result = f"{quality.get_score():.3f}"
        except KeyError as error:
            quality_result = f"KeyError: {error}"

        diagnostic = DiagnosticReport()
        diagnostic.generate(real, synth, METADATA, verbose=False)
        properties = diagnostic.get_properties().set_index("Property")["Score"]
        print(f"  {label}: QualityReport={quality_result}; "
              f"DiagnosticReport Data Structure={properties['Data Structure']:.3f}, "
              f"Data Validity={properties['Data Validity']:.3f}")


def main() -> None:
    warnings.filterwarnings("ignore")  # SDMetrics deprecation and constant-input warnings
    rng = np.random.default_rng(0)
    real = sample_table(rng)
    cases = failure_cases(real, rng)

    print(f"sdmetrics {sdmetrics.__version__}, synthscore {ss.__version__}, rows={N_ROWS}, seed=0\n")
    for title, fn in (("SDMetrics QualityReport (1 = best)", sdmetrics_scores),
                      ("synthscore (0 = best)", synthscore_scores)):
        table = pd.DataFrame({name: fn(real, synth) for name, synth in cases.items()})
        print(title, table.to_string(float_format=lambda v: f"{v:.3f}"), sep="\n", end="\n\n")

    compare_missing_column_reports(real, cases["x all missing"])

    print("\nShared quantities on perturbed and shuffled columns (1 - SDMetrics vs synthscore)")
    shuffled = cases["columns shuffled"]
    noisy = real.assign(x=real["x"] + 0.5 * rng.normal(size=N_ROWS))
    marg = ss.marginal.evaluate(real, noisy, SCHEMA).details["numerical"].set_index("column")
    print("  KS x       ", 1 - KSComplement.compute(real["x"], noisy["x"]), marg.loc["x", "ks"])
    noisy["c"] = np.where(rng.random(N_ROWS) < 0.2, "a", real["c"])
    cat = ss.marginal.evaluate(real, noisy, SCHEMA).details["categorical"].set_index("column")
    print("  TVD c      ", 1 - TVComplement.compute(real["c"], noisy["c"]), cat.loc["c", "tvd"])
    pairs = ss.joint.evaluate(real, shuffled, SCHEMA).details["pairs"].set_index(["a", "b"])
    print("  pair TVD cd", 1 - ContingencySimilarity.compute(real[["c", "d"]], shuffled[["c", "d"]]),
          pairs.loc[("c", "d"), "pair_tvd"])

    print("\nz -> 3z + 10: ContingencySimilarity with shared bins vs inside the report")
    shifted = cases["z -> 3z + 10"]
    report = QualityReport()
    report.generate(real, shifted, METADATA, verbose=False)
    inside = report.get_details("Column Pair Trends").set_index(["Column 1", "Column 2"])["Score"]
    for other in ("c", "d"):
        direct = ContingencySimilarity.compute(
            real[["z", other]], shifted[["z", other]], continuous_column_names=["z"])
        print(f"  z-{other}: standalone={direct:.3f}  report={inside[('z', other)]:.3f}")

    print("\nDepleted upper tail with the same median and range")
    real_tail = pd.DataFrame({"x": np.arange(-100, 101)})
    synth_tail = real_tail.assign(x=real_tail["x"].mask(real_tail["x"].between(80, 99), 75))
    r, s = real_tail["x"], synth_tail["x"]
    for metric in (KSComplement, RangeCoverage, BoundaryAdherence):
        print(f"  SDMetrics {metric.__name__}: {metric.compute(r, s):.3f}")
    print(f"  SDMetrics median similarity: {StatisticSimilarity.compute(r, s, statistic='median'):.3f}")
    tail_report = ss.numeric_shape.evaluate(
        real_tail, synth_tail, ss.TableSchema(numerical=["x"]), quantiles=(0.1, 0.5, 0.9),
    )
    print(tail_report.details["quantiles"].to_string(index=False))
    print(tail_report.details["tails"].to_string(index=False))


if __name__ == "__main__":
    main()
