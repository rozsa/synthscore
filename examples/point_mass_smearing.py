"""Point-mass smearing demo with optional PDF comparison report.

Requires the reporting extra::

    pip install -e '.[reporting]'
    python examples/point_mass_smearing.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import synthscore as ss


def sample(n: int, rng: np.random.Generator) -> pd.DataFrame:
    y = rng.lognormal(2, 0.5, n)
    y[rng.random(n) < 0.35] = 0.0
    return pd.DataFrame({"payout": y})


def smear(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = frame.copy()
    mask = out["payout"].eq(0)
    out.loc[mask, "payout"] = rng.uniform(0.01, 0.15, int(mask.sum()))
    return out


def main() -> None:
    rng = np.random.default_rng(7)
    reference = sample(2000, rng)
    holdout = sample(1000, rng)
    schema = ss.TableSchema(numerical=["payout"])

    runs = {
        "faithful": {0: sample(1000, rng), 1: sample(1000, rng)},
        "smeared": {0: smear(sample(1000, rng), rng), 1: smear(sample(1000, rng), rng)},
    }
    comparison = ss.compare_runs(
        holdout, runs, schema, reference=reference, baseline="faithful", full=True,
    )
    print(comparison.summary.to_string(index=False))

    out = Path("examples/reports")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "point_mass_smearing.pdf"
    ss.reporting.write_comparison_report(comparison, path)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
