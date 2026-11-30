"""CPU smoke for rare-slice and higher-order XOR probes (Rev 7 follow-up).

Does not train generators. Writes a distinct results directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import synthscore as ss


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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seed", type=int, default=20261130)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    for case, sampler, schema_cols in (
        ("rare_category", sample_rare, ["c", "b"]),
        ("xor", sample_xor, ["a", "b", "c"]),
    ):
        schema = ss.TableSchema(categorical=schema_cols)
        for severity in (0.0, 1.0):
            for trial in range(args.trials):
                rng = np.random.default_rng([args.seed, hash(case) % 10_000, trial, int(severity * 100)])
                real = sampler(rng, args.n, 0.0)
                synth = sampler(rng, args.n, severity)
                rare = ss.rare_slices.evaluate(real, synth, schema, reference=real, max_mass=0.05)
                order = ss.higher_order.evaluate(real, synth, schema)
                joint = ss.joint.evaluate(real, synth, schema)
                marginal = ss.marginal.evaluate(real, synth, schema)
                row = {
                    "case": case,
                    "severity": severity,
                    "trial": trial,
                    "n": args.n,
                    "marginal.cat_tvd": marginal.scores["marginal.cat_tvd"],
                    "joint.pair_tvd": joint.scores["joint.pair_tvd"],
                    **{k: float(v) if v == v else np.nan for k, v in rare.scores.items()},
                    **{k: float(v) if v == v else np.nan for k, v in order.scores.items()},
                }
                if case == "rare_category" and not rare.details["rare_levels"].empty:
                    rare_row = rare.details["rare_levels"].query("level == 'rare'")
                    if not rare_row.empty:
                        row["rare_target_present_synth"] = bool(rare_row.iloc[0].present_synth)
                        row["rare_target_abs_gap"] = float(rare_row.iloc[0].abs_gap)
                rows.append(row)

    trials = pd.DataFrame(rows)
    trials.to_csv(args.output / "trials.csv", index=False)
    summary = (
        trials.groupby(["case", "severity"], sort=True)
        .agg(
            {
                "marginal.cat_tvd": "mean",
                "joint.pair_tvd": "mean",
                "rare.missed_rate": "mean",
                "rare.max_abs_gap": "mean",
                "higher_order.max_triple_tvd": "mean",
                "higher_order.max_conditional_tvd": "mean",
                "higher_order.max_pair_contrast": "mean",
            }
        )
        .reset_index()
    )
    summary.to_csv(args.output / "summary.csv", index=False)
    meta = {
        "seed": args.seed,
        "n": args.n,
        "trials": args.trials,
        "note": "Simulator-only; opt-in probes; not a claim of production superiority.",
    }
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
