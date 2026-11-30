"""Structural discover → characterize → confirm findings (no new aggregate scores)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import synthscore as ss
from synthscore.reporting._findings import (
    KIND_CLUSTER_GEOMETRY,
    KIND_CONDITIONAL_VARIANCE,
    KIND_TAIL_ATTRIBUTION,
)
from synthscore.reporting._overview import PAGE_FINDINGS, PAGE_ZOOM, question_page_order
from synthscore.reporting._structural import (
    characterize_tables,
    collect_structural_findings,
    confirm_findings_by_fold,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from localization.fixtures import draw  # noqa: E402


def test_question_order_zooms_only_for_spike_findings():
    from synthscore.reporting._overview import PAGE_STRUCTURAL

    assert PAGE_ZOOM not in question_page_order(
        n_models=2,
        has_findings=True,
        has_spike_details=False,
        has_spike_findings=False,
    )
    assert PAGE_ZOOM in question_page_order(
        n_models=2,
        has_findings=True,
        has_spike_details=True,
        has_spike_findings=True,
    )
    order = question_page_order(
        n_models=2,
        has_findings=True,
        has_spike_details=False,
        has_spike_findings=False,
        has_cluster_geometry=True,
    )
    assert order.index(PAGE_FINDINGS) < order.index(PAGE_STRUCTURAL)


def test_characterize_pilot_positives_and_nulls():
    rng = np.random.default_rng(20261130)
    cases = {
        "tails": KIND_TAIL_ATTRIBUTION,
        "clusters": KIND_CLUSTER_GEOMETRY,
        "categories": KIND_CONDITIONAL_VARIANCE,
    }
    for case, expected in cases.items():
        schema = (
            ss.TableSchema(numerical=["x", "y"])
            if case != "categories"
            else ss.TableSchema(numerical=["y"], categorical=["c1", "c2", "c3"])
        )
        reference = draw(case, "null", 12_000, rng)
        real = draw(case, "null", 2000, rng)
        dirty = draw(case, "late", 2000, rng)
        clean = draw(case, "null", 2000, rng)
        found = characterize_tables(real, dirty, schema, generator="late", reference=reference)
        assert any(item.kind == expected for item in found), (case, [item.kind for item in found])
        nulls = characterize_tables(real, clean, schema, generator="null", reference=reference)
        assert nulls == []


def test_confirm_requires_fold_persistence():
    item_key = (KIND_TAIL_ATTRIBUTION, "late", ("x", "y"))
    candidate = characterize_tables(
        draw("tails", "null", 2000, np.random.default_rng(1)),
        draw("tails", "late", 2000, np.random.default_rng(2)),
        ss.TableSchema(numerical=["x", "y"]),
        generator="late",
        reference=draw("tails", "null", 4000, np.random.default_rng(0)),
    )
    assert candidate
    kept = confirm_findings_by_fold(candidate, [{item_key}, {item_key}], min_fraction=0.5)
    assert kept and kept[0].kind == KIND_TAIL_ATTRIBUTION
    dropped = confirm_findings_by_fold(candidate, [{item_key}, set()], min_fraction=1.0)
    assert dropped == []


def test_collect_structural_findings_from_cv_report():
    rng = np.random.default_rng(11)
    n = 900
    data = draw("categories", "null", n, rng)
    splits = ss.make_splits(len(data), folds=2, repeats=1, random_state=3)
    schema = ss.TableSchema(numerical=["y"], categorical=["c1", "c2", "c3"])

    def samples(variant: str) -> pd.DataFrame:
        parts = []
        for (repeat, fold), rows in splits.groupby(["repeat", "fold"]):
            holdout_n = int((rows["part"] == "holdout").sum())
            parts.append(
                draw("categories", variant, holdout_n, rng).assign(
                    repeat=repeat, fold=fold, seed=0
                )
            )
        return pd.concat(parts, ignore_index=True)

    report = ss.evaluate_samples(
        data,
        {"null": samples("null"), "late": samples("late")},
        schema,
        splits=splits,
    )
    found = collect_structural_findings(report.folds, ["late"])
    assert any(item.kind == KIND_CONDITIONAL_VARIANCE for item in found)
    assert collect_structural_findings(report.folds, ["null"]) == []


def test_cluster_geometry_pages_draw_scatters(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_pdf import PdfPages

    from synthscore.reporting._findings import Finding, write_cluster_geometry_pages

    rng = np.random.default_rng(9)
    target = draw("clusters", "null", 800, rng)
    early = draw("clusters", "early", 800, rng)
    tables = {"Holdout": target, "early": early}
    finding = Finding(
        kind=KIND_CLUSTER_GEOMETRY,
        generator="early",
        columns=("x", "y"),
        severity=0.1,
        region="bridge_vs_minority_core",
        evidence={"bridge_mass_gap": 0.08, "small_core_mass_gap": 0.12},
        summary="bridge",
    )
    path = tmp_path / "cluster.pdf"
    with PdfPages(path) as pdf:
        pages = write_cluster_geometry_pages(
            pdf,
            "Demo",
            "Cluster geometry views",
            "Header",
            [finding],
            tables,
            {"early": "#1E7C86"},
            11.7,
        )
    assert pages and path.stat().st_size > 1000


def test_cv_report_surfaces_structural_finding_without_spike_zoom(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_pdf import PdfPages

    rng = np.random.default_rng(12)
    n = 900
    data = draw("tails", "null", n, rng)
    splits = ss.make_splits(len(data), folds=2, repeats=1, random_state=4)
    schema = ss.TableSchema(numerical=["x", "y"])

    def samples(variant: str) -> pd.DataFrame:
        parts = []
        for (repeat, fold), rows in splits.groupby(["repeat", "fold"]):
            holdout_n = int((rows["part"] == "holdout").sum())
            parts.append(
                draw("tails", variant, holdout_n, rng).assign(repeat=repeat, fold=fold, seed=0)
            )
        return pd.concat(parts, ignore_index=True)

    report = ss.evaluate_samples(
        data,
        {"null": samples("null"), "late": samples("late")},
        schema,
        splits=splits,
    )
    headings = []
    original = PdfPages.savefig

    def record(self, figure=None, **options):
        if figure is not None and len(figure.texts) >= 2:
            headings.append(figure.texts[1].get_text())
        return original(self, figure, **options)

    PdfPages.savefig = record
    try:
        path = ss.reporting.write_cross_validation_report(
            report,
            tmp_path / "structural.pdf",
            baseline="null",
            skip_perfect=True,
            structural_findings=True,
        )
    finally:
        PdfPages.savefig = original

    assert path.stat().st_size > 1000
    assert any(PAGE_FINDINGS in heading for heading in headings)
    # Continuous tails analogue has no spike atoms → no zoom page.
    assert not any(PAGE_ZOOM in heading for heading in headings)


def test_public_marginal_plot_helpers_draw():
    pytest.importorskip("matplotlib")

    rng = np.random.default_rng(3)
    tables = {
        "reference": draw("clusters", "null", 400, rng),
        "late": draw("clusters", "late", 400, rng),
    }
    ks = ss.reporting.marginal_ks_frame(tables, ["x", "y"], reference="reference")
    assert float(ks.loc["reference", "x"]) == 0.0
    assert float(ks.loc["late", "x"]) > 0.0
    bars = ss.reporting.plot_ks_bars(tables, ["x", "y"], reference="reference")
    dens = ss.reporting.plot_marginal_densities(
        tables, ["x", "y"], reference_name="reference"
    )
    assert bars is not None and dens is not None
    import matplotlib.pyplot as plt

    plt.close(bars)
    plt.close(dens)
