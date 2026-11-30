"""Findings summary and spike-zoom helpers use existing spike detail rows only."""

import numpy as np
import pandas as pd
import pytest

import synthscore as ss
from synthscore.reporting._cross_validation import (
    PAGE_DISTRIBUTIONS,
    PAGE_FIDELITY,
    PAGE_FINDINGS,
    PAGE_OVERALL,
    PAGE_RELATIVE,
    PAGE_TABLES,
    PAGE_ZOOM,
    question_page_order,
    uses_overall_score_folds,
)
from synthscore.reporting._findings import (
    SpikeFinding,
    _finding_blurb,
    _finding_stats_line,
    spike_findings,
    write_findings_pages,
    write_spike_zoom_pages,
)


def _details(rows):
    return pd.DataFrame(rows)


def test_spike_findings_surface_large_mass_and_smear_gaps():
    details = _details(
        [
            {
                "_generator": "blurred",
                "column": "y",
                "atom": 0.0,
                "mass_gap": -0.20,
                "smear_gap": 0.22,
                "retention": 0.45,
                "band_width": 10.0,
            },
            {
                "_generator": "blurred",
                "column": "y",
                "atom": 1000.0,
                "mass_gap": -0.01,
                "smear_gap": 0.01,
                "retention": 0.98,
                "band_width": 10.0,
            },
            {
                "_generator": "clean",
                "column": "y",
                "atom": 0.0,
                "mass_gap": -0.01,
                "smear_gap": 0.0,
                "retention": 0.99,
                "band_width": 10.0,
            },
        ]
    )
    found = spike_findings(details, ["blurred", "clean"])
    assert len(found) == 1
    assert found[0].generator == "blurred"
    assert found[0].atom == 0.0
    assert found[0].mass_gap == pytest.approx(-0.20)


def test_spike_findings_do_not_cancel_opposing_fold_gaps():
    details = _details(
        [
            {
                "_generator": "swing",
                "column": "y",
                "atom": 0.0,
                "mass_gap": -0.20,
                "smear_gap": 0.22,
                "retention": 0.40,
                "band_width": 5.0,
            },
            {
                "_generator": "swing",
                "column": "y",
                "atom": 0.0,
                "mass_gap": 0.20,
                "smear_gap": -0.22,
                "retention": 1.60,
                "band_width": 5.0,
            },
        ]
    )
    found = spike_findings(details, ["swing"])
    assert len(found) == 1
    # Signed means would be ~0; absolute mass / retention still surfaces the atom.
    assert found[0].severity >= 0.20
    assert abs(found[0].mass_gap) == pytest.approx(0.20)
    assert found[0].mass_abs == pytest.approx(0.20)
    assert found[0].mass_sign_conflict and found[0].smear_sign_conflict
    blurb = _finding_blurb(found[0]).lower()
    assert "fold-level signs disagree" in blurb
    assert "majority-sign" in blurb
    lifted = found[0].as_finding()
    assert lifted.evidence.get("mass_sign_conflict") == 1.0
    assert "Sign-unstable" in _finding_stats_line(lifted)


def test_under_smear_alone_does_not_surface_without_mass_or_retention():
    details = _details(
        [
            {
                "_generator": "thin",
                "column": "y",
                "atom": 0.0,
                "mass_gap": -0.01,
                "smear_gap": -0.20,
                "retention": 0.99,
                "band_width": 1.0,
            },
        ]
    )
    assert spike_findings(details, ["thin"]) == []


def test_underfill_smear_blurb_when_mass_finding_shows_negative_smear():
    details = _details(
        [
            {
                "_generator": "thin",
                "column": "y",
                "atom": 0.0,
                "mass_gap": -0.20,
                "smear_gap": -0.18,
                "retention": 0.99,
                "band_width": 1.0,
            },
        ]
    )
    found = spike_findings(details, ["thin"])
    assert len(found) == 1
    text = _finding_blurb(found[0]).lower()
    assert "underfills nearby mass" in text
    assert "excess mass nearby" not in text


def test_spike_findings_ignore_references_not_listed_as_models():
    details = _details(
        [
            {
                "_generator": "truth",
                "column": "y",
                "atom": 0.0,
                "mass_gap": -0.5,
                "smear_gap": 0.4,
                "retention": 0.2,
                "band_width": 1.0,
            },
            {
                "_generator": "model",
                "column": "y",
                "atom": 0.0,
                "mass_gap": -0.02,
                "smear_gap": 0.01,
                "retention": 0.97,
                "band_width": 1.0,
            },
        ]
    )
    assert spike_findings(details, ["model"]) == []


def test_two_model_outline_uses_relative_page_not_overall_folds():
    assert not uses_overall_score_folds(2)
    assert uses_overall_score_folds(3)
    assert question_page_order(n_models=2, has_findings=True, has_spike_details=True) == [
        PAGE_FINDINGS,
        PAGE_RELATIVE,
        PAGE_TABLES,
        PAGE_DISTRIBUTIONS,
        PAGE_FIDELITY,
        PAGE_ZOOM,
    ]
    assert PAGE_OVERALL not in question_page_order(n_models=2, has_findings=True, has_spike_details=True)
    assert question_page_order(n_models=3, has_findings=False, has_spike_details=False) == [
        PAGE_TABLES,
        PAGE_DISTRIBUTIONS,
    ]


def test_findings_and_zoom_pages_write_when_matplotlib_is_available(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_pdf import PdfPages

    findings = [
        SpikeFinding("blurred", "y", 0.0, -0.20, 0.22, 0.45, 25.0, 0.22),
        SpikeFinding("blurred", "y", 1000.0, -0.16, 0.15, 0.58, 25.0, 0.16),
    ]
    tables = {
        "Target": pd.DataFrame({"y": np.r_[np.zeros(40), np.full(40, 1000.0), np.linspace(200, 800, 20)]}),
        "blurred": pd.DataFrame({"y": np.r_[np.full(10, 0.0), np.linspace(5, 40, 50), np.full(40, 1000.0)]}),
    }
    colors = {"blurred": "#1E7C86"}
    path = tmp_path / "findings.pdf"
    with PdfPages(path) as pdf:
        pages = write_findings_pages(pdf, "Demo", PAGE_FINDINGS, "Header", findings, colors)
        pages += write_spike_zoom_pages(
            pdf,
            "Demo",
            PAGE_ZOOM,
            "Detail",
            findings,
            tables,
            colors,
            11.7,
        )
    assert path.stat().st_size > 1000
    assert len(pages) >= 2


def test_cross_validation_report_surfaces_findings_before_tables(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_pdf import PdfPages

    rng = np.random.default_rng(0)
    n = 120
    payout = np.where(
        rng.random(n) < 0.4,
        0.0,
        np.where(rng.random(n) < 0.5, 1000.0, rng.normal(500, 80, n)),
    )
    data = pd.DataFrame({"y": payout})
    splits = ss.make_splits(len(data), folds=2, repeats=1)
    schema = ss.TableSchema(numerical=["y"])

    def samples_for(blur: bool) -> pd.DataFrame:
        parts = []
        for (repeat, fold), rows in splits.groupby(["repeat", "fold"]):
            held = data.iloc[rows.loc[rows["part"] == "holdout", "row"]][["y"]].copy()
            if blur:
                hit = held["y"].eq(0.0)
                held.loc[hit, "y"] = rng.uniform(1, 30, int(hit.sum()))
            parts.append(held.assign(repeat=repeat, fold=fold, seed=0))
        return pd.concat(parts, ignore_index=True)

    report = ss.evaluate_samples(
        data,
        {"sharp": samples_for(False), "smear": samples_for(True)},
        schema,
        splits=splits,
    )
    headings = []
    original = PdfPages.savefig

    def record(self, figure=None, **options):
        # Masthead: report name, then the large page heading.
        if len(figure.texts) >= 2:
            headings.append(figure.texts[1].get_text())
        return original(self, figure, **options)

    PdfPages.savefig = record
    try:
        path = ss.reporting.write_cross_validation_report(
            report,
            tmp_path / "r.pdf",
            baseline="sharp",
            skip_perfect=True,
        )
    finally:
        PdfPages.savefig = original

    assert path.stat().st_size > 1000
    expected = question_page_order(n_models=2, has_findings=True, has_spike_details=True)
    # PAGE_TABLES is a dispatch key; table mastheads use "overall scores" / "detailed gaps".
    titled = [page for page in expected if page != PAGE_TABLES]
    matched = [page for page in titled if any(page in heading for heading in headings)]
    assert matched == titled
    assert not any(heading == PAGE_OVERALL or heading.endswith(f": {PAGE_OVERALL}") for heading in headings)
    table_pages = [h for h in headings if "overall scores" in h or "detailed gaps" in h]
    assert table_pages
    findings_i = headings.index(next(h for h in headings if PAGE_FINDINGS in h))
    distributions_i = headings.index(next(h for h in headings if PAGE_DISTRIBUTIONS in h))
    assert findings_i < headings.index(table_pages[0]) < distributions_i
