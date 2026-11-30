"""Self-contained SynthScore quickstart (no external data or GPU).

Run from the repo root after ``pip install -e .``::

    python examples/quickstart.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import synthscore as ss


def sample(n: int, rng: np.random.Generator) -> pd.DataFrame:
    y = rng.lognormal(2, 0.5, n)
    y[rng.random(n) < 0.35] = 0.0
    return pd.DataFrame({"payout": y})


def main() -> None:
    rng = np.random.default_rng(42)
    reference = sample(2000, rng)
    real = sample(1000, rng)
    synthetic = sample(1000, rng)

    # Simulate a generator that smears exact zeros into a thin nearby band.
    mask = synthetic["payout"].eq(0)
    synthetic.loc[mask, "payout"] = rng.uniform(0.01, 0.15, int(mask.sum()))

    schema = ss.TableSchema(numerical=["payout"], categorical=[])
    report = ss.diagnose(real, synthetic, schema, reference=reference, full=True)
    spikes = report.details["spikes"]
    print(spikes.to_string(index=False))
    row = spikes.iloc[0]
    print(
        "\n"
        f"Real zero frequency:      {100 * row.real_mass:.1f}%\n"
        f"Synthetic zero frequency: {100 * row.synth_mass:.1f}%\n"
        f"Exact-mass gap:           {100 * row.mass_gap:.1f} pp\n"
        f"Nearby excess (smear):    {100 * row.smear_gap:+.1f} pp"
    )


if __name__ == "__main__":
    main()
