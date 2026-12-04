"""Dataset-level benchmark reporting and matched screening summaries."""

import numpy as np
import pandas as pd
import pytest

from synthscore.reporting import summarize_benchmark


def test_benchmark_reports_paired_effects_and_keeps_screens_separate():
    scores = pd.DataFrame([
        ("a", "f1", "base", "loss", 3), ("a", "f1", "new", "loss", 1),
        ("b", "f2", "base", "loss", 2), ("b", "f2", "new", "loss", np.nan),
        ("c", "f2", "base", "loss", np.inf), ("c", "f2", "new", "loss", 9),
        ("a", "f1", "base", "gain", 1), ("a", "f1", "new", "gain", 4),
    ], columns=["dataset", "family", "generator", "metric", "value"])
    screens = pd.DataFrame([
        ("a", "base", "strict", True), ("a", "new", "strict", False),
        ("b", "base", "strict", True), ("b", "new", "strict", pd.NA),
        ("c", "base", "strict", False), ("c", "new", "strict", True),
    ], columns=["dataset", "generator", "rule", "flag"])
    result = summarize_benchmark(scores, baseline="base", higher_is_better=("gain",), screens=screens)
    summary = result.summary.set_index("metric")
    assert summary.loc["loss", ["n_datasets", "n_paired", "mean_baseline", "mean_candidate"]].tolist() == [
        3, 1, 3, 1,
    ]
    assert summary.mean_error_delta.to_dict() == {"loss": -2, "gain": -3}
    assert summary.improved.to_dict() == {"loss": 1, "gain": 1}
    family = result.by_family.query("family == 'f2' and metric == 'loss'").iloc[0]
    assert family.n_paired == 0 and np.isnan(family.mean_error_delta)
    assert len(result.dataset_effects) == 6
    screen = result.sensitivity.iloc[0]
    assert [screen.n_paired, screen.baseline_failures, screen.candidate_failures] == [2, 1, 1]
    assert [screen.cleared, screen.appeared, screen.persisted] == [1, 1, 0]


def test_benchmark_rejects_duplicate_dataset_scores():
    scores = pd.DataFrame({
        "dataset": ["a", "a"], "generator": ["base", "base"], "metric": ["loss", "loss"], "value": [1, 2],
    })
    with pytest.raises(ValueError, match="one row per dataset"):
        summarize_benchmark(scores, baseline="base")


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_benchmark_pdf_puts_continuous_effects_before_thresholds(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_pdf import PdfPages

    from synthscore.reporting import write_benchmark_report

    scores = pd.DataFrame({
        "dataset": ["a", "a"], "family": ["test family", "test family"],
        "generator": ["base", "new"], "metric": ["loss", "loss"], "value": [3, 1],
    })
    screens = scores[["dataset", "generator"]].assign(rule="wide", flag=[True, False])
    report = summarize_benchmark(scores, baseline="base", screens=screens)
    headings = []
    savefig = PdfPages.savefig

    def record(self, figure, **kwargs):
        headings.append(figure.texts[1].get_text())
        return savefig(self, figure, **kwargs)

    monkeypatch.setattr(PdfPages, "savefig", record)
    path = write_benchmark_report(report, tmp_path / "benchmark.pdf", notes=["Fixed rules."])
    assert path.stat().st_size
    assert headings == [
        "Paired dataset effects", "Changes across individual datasets",
        "Effects by dataset family", "Threshold sensitivity", "Benchmark methods",
    ]


def test_benchmark_headlines_use_registered_or_explicit_metric_direction():
    scores = pd.DataFrame([
        (i, arm, metric, value)
        for i in range(12)
        for metric in ("marginal.cat_coverage", "custom_loss")
        for arm, value in (("base", 0.9), ("new", 0.8))
    ], columns=["dataset", "generator", "metric", "value"])
    report = summarize_benchmark(scores, baseline="base")
    assert report.consistent_effects().set_index("metric").direction.to_dict() == {
        "marginal.cat_coverage": "Higher error",
    }
    report = summarize_benchmark(scores, baseline="base", lower_is_better=("custom_loss",))
    assert report.consistent_effects().set_index("metric").direction.to_dict() == {
        "marginal.cat_coverage": "Higher error", "custom_loss": "Lower error",
    }


def test_matched_support_replaces_scalar_effects_without_fallback():
    scores = pd.DataFrame([
        (dataset, arm, "marginal.num_ks", value)
        for dataset in ("a", "b")
        for arm, value in (("base", 0.8), ("new", 0.2))
    ], columns=["dataset", "generator", "metric", "value"])
    support = pd.DataFrame([
        ("a", "new", "marginal.num_ks", 0.4, 0.1, 2, 5),
    ], columns=[
        "dataset", "generator", "metric", "matched_value", "matched_baseline",
        "n_matched", "n_applicable",
    ])
    report = summarize_benchmark(scores, baseline="base", matched_support=support)
    row = report.summary.iloc[0]
    assert row.n_paired == row.worsened == 1
    assert row.mean_error_delta == pytest.approx(0.3)
    assert report.dataset_effects.loc[lambda rows: rows.dataset.eq("b"), "error_delta"].isna().all()
