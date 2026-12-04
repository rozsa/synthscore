"""Dataset-level recurrence summaries for localized diagnostic families."""

import pandas as pd
import pytest

import synthscore as ss


def _report(values):
    rows = pd.DataFrame(
        [
            {
                "column": column,
                "ks": value,
                "n_valid_real": 100,
                "n_valid_synth": 100,
            }
            for column, value in values
        ]
    )
    return ss.MetricReport(scores={}, details={"numerical": rows})


def test_weakness_summary_uses_one_maximum_vote_per_dataset():
    report = ss.reporting.summarize_weaknesses(
        {
            "table-a": _report([("x", 0.1), ("y", 0.4)]),
            "table-b": _report([("x", 0.2)]),
            "table-c": _report([("x", 0.0)]),
        },
        min_severity={"numerical_marginal_ks": 0.3},
    )
    summary = report.summary.set_index("family").loc["numerical_marginal_ks"]
    assert summary.n_datasets_total == 3
    assert summary.n_datasets_applicable == 3
    assert summary.n_datasets_nonzero == 2
    assert summary.nonzero_gap_rate == pytest.approx(2 / 3)
    assert summary.n_datasets_exceeding_threshold == 1
    assert summary.threshold_exceedance_rate == pytest.approx(1 / 3)
    assert summary.min_severity == pytest.approx(0.3)
    assert summary.mean_dataset_max_severity == pytest.approx(0.2)
    assert summary.n_localized_findings == 4

    findings = report.dataset_findings.set_index("dataset")
    assert findings.loc["table-a", "severity"] == pytest.approx(0.4)
    assert findings.loc["table-a", "columns"] == ("y",)
    assert findings.loc["table-a", "n_findings"] == 2


def test_weakness_summary_validates_reports_and_thresholds():
    with pytest.raises(ValueError, match="nonempty"):
        ss.reporting.summarize_weaknesses({})
    with pytest.raises(TypeError, match="MetricReport"):
        ss.reporting.summarize_weaknesses({"table": object()})
    with pytest.raises(ValueError, match="tie_tolerance"):
        ss.reporting.summarize_weaknesses({"table": _report([])}, tie_tolerance=-1)
    with pytest.raises(ValueError, match="unknown diagnostic families"):
        ss.reporting.summarize_weaknesses(
            {"table": _report([("x", 0.1)])},
            min_severity={"unknown": 0.1},
        )
    with pytest.raises(ValueError, match="min_severity values"):
        ss.reporting.summarize_weaknesses(
            {"table": _report([("x", 0.1)])},
            min_severity={"numerical_marginal_ks": -1},
        )


def test_weakness_summary_returns_empty_tables_when_no_candidates():
    report = ss.reporting.summarize_weaknesses({"table": ss.MetricReport(scores={}, details={})})
    assert report.summary.empty
    assert report.dataset_findings.empty
