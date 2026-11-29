"""Run pinned TabGenEval and SynthScore on small, seeded tabular diagnostics."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import tabgen_eval as tge
from tabgen_eval.metrics import Shape, Trend

import synthscore as ss

SEED = 1309
NUMERIC = ["x", "y", "atom"]
CATEGORICAL = ["a", "b", "parity"]
TARGET = "target"


def sample(rng, n):
    a, b = rng.integers(0, 2, (2, n))
    x = rng.normal(size=n)
    y = x + rng.normal(0, 0.25, size=n)
    atom = np.where(rng.random(n) < 0.4, 0, 1 + rng.random(n))
    target = y + 1.5 * a + rng.normal(0, 0.4, size=n)
    return pd.DataFrame(
        dict(x=x, y=y, atom=atom, a=a.astype(str), b=b.astype(str), parity=(a ^ b).astype(str), target=target)
    )


def cases(train, candidate):
    # Only generated values change. The test and training pools are fixed.
    yield "iid", candidate
    yield "tail_shift", candidate.assign(y=lambda table: table.y + 5 * (table.y > 1.65))
    yield "atom_smear", candidate.assign(atom=lambda table: table.atom.mask(table.atom == 0, 0.001))
    yield "xor_flip", candidate.assign(parity=lambda table: table.parity.map({"0": "1", "1": "0"}))
    yield "missing_x", candidate.assign(x=lambda table: table.x.mask(table.index % 4 == 0))
    yield "train_copies", train.iloc[: len(candidate)].reset_index(drop=True)


def classification(frame):
    return frame.assign(target=lambda table: (table.target > 0.75).astype(str))


def synth_summary(train, test, candidate):
    schema = ss.TableSchema(numerical=[*NUMERIC, TARGET], categorical=CATEGORICAL)
    report = ss.diagnose(
        test,
        candidate,
        schema,
        reference=train,
        full=True,
        coverage=True,
        random_state=SEED,
        min_group_count=10,
        pair_partition="atom_aware_v1",
        localized_pairs=[("atom", "a"), ("a", "parity")],
        profile_columns=["y", "atom"],
    )
    scores = dict(report.scores)
    for name, value in scores.items():
        scores[name] = (
            float(value)
            if np.isfinite(value)
            else (None if np.isnan(value) else ("+inf" if value > 0 else "-inf"))
        )
    details = {
        name: json.loads(report.details[name].to_json(orient="records"))
        for name in (
            "categorical",
            "numerical",
            "groups",
            "metric_coverage",
            "localized_pairs",
            "joint_cells",
            "numeric_profile_summary",
            "wasserstein_regions",
            "copies",
        )
        if name in report.details
    }
    return {"scores": scores, "details": details}


def aligned_complements(test, candidate):
    # Metric adapters get the identical rows as SynthScore here, without evaluate() sampling.
    results = {}
    for column, numerical in (("x", True), ("parity", False)):
        numeric, categorical = ([column], []) if numerical else ([], [column])
        ref, gen = test[[column]], candidate[[column]]
        tab_schema = tge.Schema(numeric=numeric, categorical=categorical)
        value = Shape(device="cpu").compute(ref, gen, tab_schema, rng=None)["shape"]
        ss_schema = ss.TableSchema(numerical=numeric, categorical=categorical)
        metric = "marginal.num_ks" if numerical else "marginal.cat_tvd"
        distance = ss.marginal.evaluate(ref, gen, ss_schema).scores[metric]
        results[metric] = {"tabgeneval_complement": 1 - value, "synthscore": distance}
    pair = ["a", "parity"]
    ref, gen = test[pair], candidate[pair]
    value = Trend(device="cpu").compute(ref, gen, tge.Schema(categorical=pair), rng=None)["trend"]
    distance = ss.joint.evaluate(ref, gen, ss.TableSchema(categorical=pair)).scores["joint.pair_tvd"]
    results["joint.pair_tvd"] = {"tabgeneval_complement": 1 - value, "synthscore": distance}
    assert all(np.isclose(x["tabgeneval_complement"], x["synthscore"], atol=1e-12) for x in results.values())
    return results


def write_stat_summary(output):
    fields = (
        "value",
        "ideal",
        "ci_low",
        "ci_high",
        "ideal_ci_low",
        "ideal_ci_high",
        "n_eff",
        "direction",
        "value_status",
        "ideal_status",
        "flags",
    )
    rows = []
    for path in sorted(output.glob("*_tabgeneval.json")):
        report = json.loads(path.read_text())
        for group, metrics in report.get("results", {}).items():
            for metric, stats in metrics.items():
                for stat, result in stats.items():
                    row = {field: result.get(field) for field in fields}
                    row["flags"] = ",".join(row["flags"] or [])
                    rows.append(
                        dict(
                            case=path.stem.removesuffix("_tabgeneval"),
                            group=group,
                            key=f"{metric}/{stat}",
                            **row,
                        )
                    )
    pd.DataFrame(rows).to_csv(output / "tabgeneval_stats.csv", index=False)


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(SEED)
    train, test, candidate = (sample(rng, n) for n in (480, 480, 240))
    schema = tge.Schema(numeric=[*NUMERIC, TARGET], categorical=CATEGORICAL, target=TARGET)
    reports = {}
    for name, generated in cases(train, candidate):
        data = tge.EvalData(train=train, test=test, generated=generated, schema=schema)
        report = tge.evaluate(
            data,
            device="cpu",
            seed=SEED,
            n_jobs=1,
            details=True,
            uncertainty={"mode": "both", "n_replicates": 5},
        )
        report.to_json(output / f"{name}_tabgeneval.json", include_replicates=True)
        reports[name] = synth_summary(train, test, generated)
        print(f"Completed {name}", flush=True)
    cls_schema = tge.Schema(numeric=NUMERIC, categorical=[*CATEGORICAL, TARGET], target=TARGET)
    cls = tge.EvalData(test=classification(test), generated=classification(candidate), schema=cls_schema)
    tge.evaluate(
        cls,
        metrics=["mle"],
        device="cpu",
        seed=SEED,
        n_jobs=1,
        uncertainty={"mode": "both", "n_replicates": 5},
    ).to_json(
        output / "classification_tabgeneval.json",
        include_replicates=True,
    )
    missing = candidate.assign(x=np.nan)
    tge.diagnose(train, missing, schema=schema).to_json(output / "all_missing_diagnostic.json")
    missing_data = tge.EvalData(test=test, generated=missing, schema=schema)
    tge.evaluate(
        missing_data,
        metrics=["shape", "trend", "precision", "recall", "density", "coverage"],
        device="cpu",
        seed=SEED,
        n_jobs=1,
        details=True,
    ).to_json(
        output / "all_missing_tabgeneval.json",
    )
    reports["all_missing"] = synth_summary(train, test, missing)
    rare_test = sample(rng, 1000).assign(
        segment=rng.permutation(np.repeat(["rare", "regular"], [35, 965])),
    )
    rare_candidate = sample(rng, 500).assign(segment="regular")
    rare_schema = tge.Schema(numeric=["x", "y"], categorical=["segment"])
    rare_data = tge.EvalData(test=rare_test, generated=rare_candidate, schema=rare_schema)
    tge.evaluate(
        rare_data, group=["conditional_fidelity"], device="cpu", seed=SEED, n_jobs=1, details=True
    ).to_json(output / "absent_rare_tabgeneval.json")

    raw_train = pd.DataFrame(
        {"amount": [1.0, 2.0, 3.0, 4.0], "group": ["A", "A", "B", "B"], "id": [1, 2, 3, 4]}
    )
    raw_gen = pd.DataFrame(
        {
            "amount": [0.0, 5.0, 5.0, None],
            "group": ["A", "C", "C", None],
            "extra": [0, 1, 1, 2],
        }
    )
    raw_schema = tge.Schema(numeric=["amount", "id"], categorical=["group"])
    tge.diagnose(raw_train, raw_gen, schema=raw_schema).to_json(output / "raw_support_tabgeneval.json")
    (output / "aligned_complements.json").write_text(
        json.dumps(aligned_complements(test, candidate), indent=2) + "\n",
    )
    (output / "synthscore.json").write_text(json.dumps(reports, allow_nan=False, indent=2) + "\n")
    write_stat_summary(output)
    (output / "environment.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "train_rows": len(train),
                "test_rows": len(test),
                "generated_rows": len(candidate),
                "python": platform.python_version(),
                "tabgen_eval_module_version": tge.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "registered_metrics": tge.list_metrics(),
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for both packages' reports")
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
