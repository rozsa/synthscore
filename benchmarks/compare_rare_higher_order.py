"""Matched rare-category and XOR comparisons across SynthScore, SDMetrics, TabGenEval.

Reproduces the rare / higher-order follow-ups in
``docs/comparison_with_sdmetrics.md`` and ``docs/comparison_with_tabgeneval.md``.

TabGenEval is optional: when missing, SDMetrics and SynthScore still run.

    pip install -e . "sdmetrics==0.33.1"
    # optional: git+https://github.com/granica-ai/tabgen-eval.git@2c66c1f7...
    PYTHONPATH=src python benchmarks/compare_rare_higher_order.py docs/results/rare_higher_order_compare_20261130
"""

from __future__ import annotations

import argparse
import json
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sdmetrics
from sdmetrics.column_pairs import ContingencySimilarity
from sdmetrics.reports.single_table import QualityReport
from sdmetrics.single_column import CategoryCoverage, TVComplement

import synthscore as ss

SEED = 20261130
N = 1000  # keeps ~2% rare cells above TabGenEval min_count=10 in typical draws
TRIALS = 20

try:
    import tabgen_eval as tge
except ImportError:  # pragma: no cover - optional dependency
    tge = None


def sample_rare(rng, n, severity):
    u, v = rng.random((2, n))
    c = np.where(u < 0.02, "rare", np.where(u < 0.51, "a", "b"))
    c = np.where((c == "rare") & (v < severity), "a", c)
    b = np.where(rng.random(n) < 0.5, "0", "1")
    return pd.DataFrame({"c": c, "b": b})


def sample_xor(rng, n, severity):
    a = np.where(rng.random(n) < 0.5, "0", "1")
    b = np.where(rng.random(n) < 0.5, "0", "1")
    flip = rng.random(n) < severity
    c = np.where((a != b) ^ flip, "1", "0")
    return pd.DataFrame({"a": a, "b": b, "c": c})


def metadata(columns):
    return {"columns": {c: {"sdtype": "categorical"} for c in columns}}


def sdmetrics_rare(real, synth):
    report = QualityReport()
    report.generate(real, synth, metadata(["c", "b"]), verbose=False)
    props = report.get_properties().set_index("Property")["Score"]
    return {
        "sdm.quality_overall": float(report.get_score()),
        "sdm.column_shapes": float(props["Column Shapes"]),
        "sdm.column_pair_trends": float(props["Column Pair Trends"]),
        "sdm.category_coverage_c": float(CategoryCoverage.compute(real["c"], synth["c"])),
        "sdm.tv_complement_c": float(TVComplement.compute(real["c"], synth["c"])),
        "sdm.contingency_cb": float(ContingencySimilarity.compute(real[["c", "b"]], synth[["c", "b"]])),
    }


def sdmetrics_xor(real, synth):
    report = QualityReport()
    report.generate(real, synth, metadata(["a", "b", "c"]), verbose=False)
    props = report.get_properties().set_index("Property")["Score"]
    pairs = {
        "ab": ContingencySimilarity.compute(real[["a", "b"]], synth[["a", "b"]]),
        "ac": ContingencySimilarity.compute(real[["a", "c"]], synth[["a", "c"]]),
        "bc": ContingencySimilarity.compute(real[["b", "c"]], synth[["b", "c"]]),
    }
    return {
        "sdm.quality_overall": float(report.get_score()),
        "sdm.column_shapes": float(props["Column Shapes"]),
        "sdm.column_pair_trends": float(props["Column Pair Trends"]),
        "sdm.contingency_ab": float(pairs["ab"]),
        "sdm.contingency_ac": float(pairs["ac"]),
        "sdm.contingency_bc": float(pairs["bc"]),
        "sdm.mean_pair_contingency": float(np.mean(list(pairs.values()))),
    }


def synthscore_rare(real, synth):
    schema = ss.TableSchema(categorical=["c", "b"])
    rare = ss.rare_slices.evaluate(real, synth, schema, reference=real, max_mass=0.05)
    marg = ss.marginal.evaluate(real, synth, schema)
    joint = ss.joint.evaluate(real, synth, schema)
    out = {
        "ss.marginal.cat_tvd": float(marg.scores["marginal.cat_tvd"]),
        "ss.marginal.cat_coverage": float(marg.scores["marginal.cat_coverage"]),
        "ss.joint.pair_tvd": float(joint.scores["joint.pair_tvd"]),
        **{f"ss.{k}": float(v) if v == v else np.nan for k, v in rare.scores.items()},
    }
    levels = rare.details["rare_levels"]
    target = levels.loc[levels["level"] == "rare"]
    if not target.empty:
        row = target.iloc[0]
        out["ss.rare_target_present_synth"] = float(bool(row.present_synth))
        out["ss.rare_target_abs_gap"] = float(row.abs_gap)
    return out


def synthscore_xor(real, synth):
    schema = ss.TableSchema(categorical=["a", "b", "c"])
    order = ss.higher_order.evaluate(real, synth, schema)
    marg = ss.marginal.evaluate(real, synth, schema)
    joint = ss.joint.evaluate(real, synth, schema)
    return {
        "ss.marginal.cat_tvd": float(marg.scores["marginal.cat_tvd"]),
        "ss.joint.pair_tvd": float(joint.scores["joint.pair_tvd"]),
        "ss.joint.cat_cat_cramers_v_mae": float(joint.scores["joint.cat_cat_cramers_v_mae"]),
        **{f"ss.{k}": float(v) if v == v else np.nan for k, v in order.scores.items()},
    }


def _stat_value(report, key):
    try:
        value = report[key].value
    except Exception:
        return np.nan
    return float(value) if value is not None and value == value else np.nan


def tabgeneval_rare(real, synth):
    if tge is None:
        return {}
    schema = tge.Schema(categorical=["c", "b"])
    data = tge.EvalData(test=real, generated=synth, schema=schema)
    report = tge.evaluate(
        data,
        metrics=["shape", "trend", "cond_shape", "cond_trend", "recovery"],
        device="cpu",
        seed=SEED,
        n_jobs=1,
        details=True,
        uncertainty=None,
    )
    out = {
        "tge.shape": _stat_value(report, "shape/shape"),
        "tge.trend": _stat_value(report, "trend/trend"),
        "tge.cond_shape_all": _stat_value(report, "cond_shape/cond_shape_all"),
        "tge.cond_shape_rare": _stat_value(report, "cond_shape/cond_shape_rare"),
        "tge.cond_trend_all": _stat_value(report, "cond_trend/cond_trend_all"),
        "tge.cond_trend_rare": _stat_value(report, "cond_trend/cond_trend_rare"),
        "tge.recovery_all": _stat_value(report, "recovery/recovery_all"),
        "tge.recovery_rare": _stat_value(report, "recovery/recovery_rare"),
    }
    slices = report.details("recovery", level="slice")
    rare_rows = slices.loc[(slices["column"] == "c") & (slices["label"].astype(str) == "rare")]
    if not rare_rows.empty:
        row = rare_rows.iloc[0]
        out["tge.rare_slice_eligible"] = float(bool(row.get("eligible", False)))
        out["tge.rare_slice_rare"] = float(bool(row.get("rare", False)))
        recovery = row.get("recovery")
        out["tge.rare_slice_recovery"] = (
            float(recovery) if recovery is not None and recovery == recovery else np.nan
        )
        out["tge.rare_slice_candidate_count"] = float(row.get("candidate_count", np.nan))
        out["tge.rare_slice_reference_count"] = float(row.get("reference_count", np.nan))
    return out


def tabgeneval_xor(real, synth):
    if tge is None:
        return {}
    schema = tge.Schema(categorical=["a", "b", "c"])
    data = tge.EvalData(test=real, generated=synth, schema=schema)
    report = tge.evaluate(
        data,
        metrics=["shape", "trend", "cond_shape", "cond_trend", "recovery", "linear_c2st", "nonlinear_c2st"],
        device="cpu",
        seed=SEED,
        n_jobs=1,
        details=True,
        uncertainty=None,
    )
    out = {
        "tge.shape": _stat_value(report, "shape/shape"),
        "tge.trend": _stat_value(report, "trend/trend"),
        "tge.cond_shape_all": _stat_value(report, "cond_shape/cond_shape_all"),
        "tge.cond_trend_all": _stat_value(report, "cond_trend/cond_trend_all"),
        "tge.recovery_all": _stat_value(report, "recovery/recovery_all"),
        "tge.linear_c2st_auc": _stat_value(report, "linear_c2st/auc"),
        "tge.nonlinear_c2st_auc": _stat_value(report, "nonlinear_c2st/auc"),
    }
    return out


def run_trials(output: Path):
    warnings.filterwarnings("ignore")
    rows = []
    for case, sampler, sdm_fn, ss_fn, tge_fn in (
        ("rare_category", sample_rare, sdmetrics_rare, synthscore_rare, tabgeneval_rare),
        ("xor", sample_xor, sdmetrics_xor, synthscore_xor, tabgeneval_xor),
    ):
        for severity in (0.0, 1.0):
            for trial in range(TRIALS):
                rng = np.random.default_rng([SEED, hash(case) % 10_000, trial, int(severity * 100)])
                real = sampler(rng, N, 0.0)
                synth = sampler(rng, N, severity)
                row = {
                    "case": case,
                    "severity": severity,
                    "trial": trial,
                    "n": N,
                    **sdm_fn(real, synth),
                    **ss_fn(real, synth),
                    **tge_fn(real, synth),
                }
                rows.append(row)
                print(
                    f"{case} severity={severity} trial={trial}",
                    flush=True,
                )
    trials = pd.DataFrame(rows)
    trials.to_csv(output / "trials.csv", index=False)
    numeric = [c for c in trials.columns if c not in {"case", "severity", "trial", "n"}]
    summary = trials.groupby(["case", "severity"], sort=True)[numeric].mean().reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    return trials, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New or existing results directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    trials, summary = run_trials(args.output)
    env = {
        "seed": SEED,
        "n": N,
        "trials": TRIALS,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sdmetrics": sdmetrics.__version__,
        "synthscore": ss.__version__,
        "tabgen_eval": None if tge is None else tge.__version__,
        "tabgen_eval_commit_pin": "2c66c1f7f2b238bf8a8994f69f83340311b28760",
        "note": "Matched real/synth draws per trial; severity 0 = null, 1 = full corruption.",
    }
    (args.output / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()
