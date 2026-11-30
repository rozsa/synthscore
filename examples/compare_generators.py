"""Compare two generators against one holdout and write a PDF report.

Requires the reporting extra::

    pip install -e '.[reporting]'
    python examples/compare_generators.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import synthscore as ss


def _frame(n: int, rng: np.random.Generator, *, smear: bool) -> pd.DataFrame:
    age = rng.normal(40, 12, n).clip(18, 90)
    income = rng.lognormal(10.5, 0.45, n)
    education = rng.choice(["hs", "ba", "grad"], n, p=[0.45, 0.4, 0.15])
    if smear:
        # Blur education frequencies toward uniform and add income noise.
        education = rng.choice(["hs", "ba", "grad"], n)
        income = income * rng.lognormal(0.0, 0.25, n)
    return pd.DataFrame({"age": age, "income": income, "education": education})


def main() -> None:
    rng = np.random.default_rng(11)
    schema = ss.TableSchema(numerical=["age", "income"], categorical=["education"])
    reference = _frame(1500, rng, smear=False)
    holdout = _frame(800, rng, smear=False)
    runs = {
        "baseline": {0: _frame(800, rng, smear=False), 1: _frame(800, rng, smear=False)},
        "perturbed": {0: _frame(800, rng, smear=True), 1: _frame(800, rng, smear=True)},
    }
    comparison = ss.compare_runs(
        holdout, runs, schema, reference=reference, baseline="baseline", full=True,
    )
    print(comparison.summary.to_string(index=False))
    out = Path("examples/reports")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "compare_generators.pdf"
    ss.reporting.write_comparison_report(comparison, path)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
