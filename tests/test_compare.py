"""Checks for summaries across generator seeds."""

import numpy as np
import pandas as pd
import pytest

from synthscore import TableSchema, compare_runs


def test_comparison_keeps_reports_and_summarizes_worst_in_both_directions():
    real = pd.DataFrame({"x": [0, 0, 1, 1], "label": ["a", "b", "a", "b"]})
    schema = TableSchema(numerical=["x"], categorical=["label"])
    worse = real.assign(x=10, label="a")
    report = compare_runs(
        real, {"baseline": {1: real, 2: real}, "model": {3: real, 2: worse, 1: real}},
        schema, reference=real, baseline="baseline", full=True,
    )
    summary = report.summary.set_index(["generator", "metric"])
    ks = summary.loc["model", "marginal.num_ks"]
    assert ks["mean"] == pytest.approx(1 / 3)
    assert ks["median"] == 0
    assert ks["std"] == pytest.approx(1 / np.sqrt(3))
    assert ks["worst"] == 1
    assert ks["worst_seed"] == 2
    coverage = summary.loc["model", "marginal.cat_coverage"]
    assert coverage["worst"] == 0.5
    assert coverage["worst_seed"] == 2
    assert "spikes" in report.reports["model"][2].details
    assert set(report.paired["seed"]) == {1, 2}
    paired = report.paired.set_index(["seed", "metric"])
    assert paired.loc[(2, "marginal.cat_coverage"), "error_delta"] == 0.5


def test_comparison_keeps_infinite_penalties_and_counts_undefined_scores():
    real = pd.DataFrame({"x": np.arange(100)})
    schema = TableSchema(numerical=["x"])
    report = compare_runs(real, {"model": {1: real, 2: real.assign(x=np.nan)}}, schema)
    summary = report.summary.set_index("metric")
    wasserstein = summary.loc["marginal.num_wasserstein"]
    assert wasserstein["mean"] == np.inf
    assert wasserstein["worst_seed"] == 2
    assert wasserstein["n_infinite"] == 1
    assert np.isnan(wasserstein["std"])
    assert summary.loc["joint.pair_tvd", "n_undefined"] == 2
    assert pd.isna(summary.loc["joint.pair_tvd", "worst_seed"])
    assert report.paired is None


def test_comparison_reuses_ks_cutoffs_when_reference_and_sample_sizes_match(monkeypatch):
    import synthscore._diagnose as diagnostic

    original = diagnostic.bootstrap_ks_cutoff
    calls = []

    def count(reference, n_real, n_synth, **kwargs):
        calls.append((n_real, n_synth))
        return original(reference, n_real, n_synth, **kwargs)

    monkeypatch.setattr(diagnostic, "bootstrap_ks_cutoff", count)
    real = pd.DataFrame({"x": np.arange(40)})
    shifted = real + 2
    runs = {"a": {0: shifted, 1: shifted.head(30)}, "b": {0: shifted + 5}}
    result = compare_runs(real, runs, TableSchema(numerical=["x"]), full=False)
    assert calls == [(40, 40), (40, 30)]
    left = result.reports["a"][0].details["checks"].loc[0, "ks_cutoff"]
    right = result.reports["b"][0].details["checks"].loc[0, "ks_cutoff"]
    assert left == right
