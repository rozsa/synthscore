"""Opt-in C2ST appendix: defaults off; AUC shown; p-values guarded."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import synthscore as ss
from synthscore.reporting._predictive_appendix import collect_c2st_appendix


def _comparison():
    rng = np.random.default_rng(0)
    real = pd.DataFrame({"x": rng.normal(size=80), "y": rng.normal(size=80)})
    schema = ss.TableSchema(["x", "y"])
    runs = {
        "good": {0: real.copy(), 1: real.copy()},
        "shift": {
            0: real.assign(x=real.x + 2),
            1: real.assign(x=real.x + 2.1),
        },
    }
    report = ss.compare_runs(real, runs, schema, full=False)
    return report, schema


def test_collect_c2st_appendix_auc_only_by_default():
    report, schema = _comparison()
    assert report.schema is not None
    assert report.seed_samples
    assert report._samples == {}  # pooled tables are built lazily
    pooled = report.samples
    assert set(pooled) == set(report.seed_samples)
    assert len(pooled["good"]) == sum(len(f) for f in report.seed_samples["good"].values())
    scores, notes = collect_c2st_appendix(report, predictive_c2st=True)
    assert set(scores.generator) == {"good", "shift"}
    assert set(scores.seed.dropna().astype(int)) == {0, 1}
    assert set(scores.learner) == {"linear", "tree", "forest"}
    assert scores.p_holm.isna().all()
    assert (scores.loc[scores.generator == "shift", "auc"] > 0.8).all()
    assert any("discovery pointer" in n.lower() or "quality grade" in n.lower() for n in notes)
    # Schema argument optional when stored on the report.
    again, _ = collect_c2st_appendix(report, schema=schema, predictive_c2st=True)
    assert len(again) == len(scores)


def test_collect_refuses_p_values_on_duplicates_but_keeps_auc():
    rng = np.random.default_rng(1)
    base = pd.DataFrame({"x": rng.normal(size=40), "y": rng.normal(size=40)})
    real = pd.concat([base] * 4, ignore_index=True)
    schema = ss.TableSchema(["x", "y"])
    runs = {"dup": {0: real.copy()}}
    report = ss.compare_runs(real, runs, schema, full=False)
    scores, notes = collect_c2st_appendix(
        report,
        predictive_c2st={"n_permutations": 19, "exchangeable": True, "learners": ("linear",)},
    )
    assert not scores.empty
    assert scores.p_holm.isna().all()
    assert (scores.p_values_status == "refused_dependence_guard").all()
    assert any("refused" in n.lower() for n in notes)


def test_write_comparison_report_default_omits_c2st(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_pdf import PdfPages

    report, _schema = _comparison()
    text, original = [], PdfPages.savefig

    def record(self, figure=None, **options):
        for item in [*figure.texts, *(t for ax in figure.axes for t in ax.texts)]:
            text.append(item.get_text())
        return original(self, figure, **options)

    PdfPages.savefig = record
    try:
        ss.reporting.write_comparison_report(report, tmp_path / "default.pdf")
    finally:
        PdfPages.savefig = original
    assert "Experimental C2ST appendix" not in " ".join(text)


def test_write_comparison_report_opt_in_appendix(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_pdf import PdfPages

    report, _schema = _comparison()
    text, original = [], PdfPages.savefig

    def record(self, figure=None, **options):
        for item in [*figure.texts, *(t for ax in figure.axes for t in ax.texts)]:
            text.append(item.get_text())
        return original(self, figure, **options)

    PdfPages.savefig = record
    try:
        # schema inferred from report.schema
        ss.reporting.write_comparison_report(
            report,
            tmp_path / "with_c2st.pdf",
            predictive_c2st=True,
        )
    finally:
        PdfPages.savefig = original
    words = " ".join(text)
    assert "Experimental C2ST appendix" in words


def test_predictive_c2st_requires_schema(tmp_path):
    pytest.importorskip("matplotlib")
    report, _schema = _comparison()
    report.schema = None
    report.seed_samples = {}
    with pytest.raises(ValueError, match="schema"):
        ss.reporting.write_comparison_report(
            report, tmp_path / "bad.pdf", predictive_c2st=True,
        )
