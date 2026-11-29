"""Diagnose underproduction, smearing, and leakage around numeric point masses."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .._stats import nanmean
from ..schema import TableSchema
from ._base import MetricReport, ScoreSpec
from ._point_mass_transform import Indicator, _frequent_atoms, add_indicators, snap

__all__ = ["SCORES", "Indicator", "add_indicators", "evaluate", "snap"]

SCORES: dict[str, ScoreSpec] = {
    spec.name: spec
    for spec in (
        ScoreSpec("point_mass.mass_gap", 0.0, "lower", (0.0, 1.0),
                  "mean per-column absolute gap in observed atom mass"),
        ScoreSpec("point_mass.excess_smear", 0.0, "lower", (0.0, 1.0),
                  "mean positive excess of synthetic mass just outside the atom"),
        ScoreSpec("point_mass.excess_leakage", 0.0, "lower", (0.0, 1.0),
                  "mean positive excess of synthetic mass beyond a reference floor or cap"),
    )
}


def _fractions(
    values: np.ndarray, atoms: np.ndarray, tolerance: float, band: float,
    *, floor: bool, cap: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_atoms = atoms.size
    if not values.size:
        undefined = np.full(n_atoms, np.nan)
        return undefined, undefined, undefined
    right = np.searchsorted(atoms, values).clip(max=n_atoms - 1)
    left = (right - 1).clip(min=0)
    nearest = np.where(np.abs(values - atoms[left]) <= np.abs(values - atoms[right]), left, right)
    distance = np.abs(values - atoms[nearest])
    at_atom = distance <= tolerance
    mass = np.bincount(nearest[at_atom], minlength=n_atoms) / values.size
    smear = np.full(n_atoms, np.nan)
    if band > tolerance:
        nearby = ~at_atom & (distance <= band)
        smear = np.bincount(nearest[nearby], minlength=n_atoms) / values.size
    leakage = np.full(n_atoms, np.nan)
    if floor:
        leakage[0] = (values - atoms[0] < -tolerance).mean()
    if cap:
        leakage[-1] = (values - atoms[-1] > tolerance).mean()
    return mass, smear, leakage


def evaluate(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    reference: pd.DataFrame | None = None,
    min_mass: float = 0.05,
    tolerance: float = 0.0,
    band_width: float = 0.25,
) -> MetricReport:
    """Evaluate repeated numeric values in each eligible column.

    Select every exact value occurring at least twice among observed reference
    values and meeting ``min_mass``. By default, use ``real`` as the reference.
    Pass real training or context rows as ``reference`` to select atoms
    independently of real holdout rows. The synthetic table never influences
    selection or scale.

    ``tolerance`` and ``band_width`` are multiples of the reference column's
    standard deviation (ddof=0). Values within tolerance count toward atom
    mass. Values outside tolerance and within the band count toward smearing.
    Each observation contributes to its nearest selected atom, with ties
    assigned to the smaller atom.
    A reference atom with observed values on only one side defines a floor or
    cap. Values on the other side beyond tolerance count toward leakage.
    Constant reference columns have no smear band or directional leakage.

    Scores average eligible atoms within each column, then weight columns
    equally. Details include one row per atom, signed gaps, and
    the synthetic-to-real atom mass ratio. Fractions use observed values only.
    Undefined comparisons are excluded from averages, which are NaN when no
    comparison contributes. An eligible column stays in the details even if
    a scoring table has no observed values.
    """
    if not 0 < min_mass <= 1:
        raise ValueError("min_mass must be in (0, 1]")
    if not 0 <= tolerance < band_width or not np.isfinite(band_width):
        raise ValueError("expected 0 <= tolerance < band_width with finite widths")
    real = schema.prepare(real, name="real")
    synth = schema.prepare(synth, name="synth")
    selection = real if reference is None else schema.prepare(reference, name="reference")

    rows = []
    for column in schema.numerical:
        ref = selection[column].dropna().to_numpy()
        values, counts = np.unique(ref, return_counts=True)
        if not counts.size:
            continue
        selected = _frequent_atoms(counts, min_mass)
        if not selected.any():
            continue
        atoms = values[selected]
        reference_masses = counts[selected] / ref.size
        scale = 0.0 if values.size == 1 else ref.std()
        width, band = tolerance * scale, band_width * scale
        sides = ["interior"] * atoms.size
        floor = values.size > 1 and selected[0]
        cap = values.size > 1 and selected[-1]
        if values.size == 1:
            sides[0] = "constant"
        if floor:
            sides[0] = "floor"
        if cap:
            sides[-1] = "cap"
        r = real[column].dropna().to_numpy()
        s = synth[column].dropna().to_numpy()
        real_stats = _fractions(r, atoms, width, band, floor=floor, cap=cap)
        synth_stats = _fractions(s, atoms, width, band, floor=floor, cap=cap)
        for i, atom in enumerate(atoms):
            real_mass, real_smear, real_leakage = (stat[i] for stat in real_stats)
            synth_mass, synth_smear, synth_leakage = (stat[i] for stat in synth_stats)
            rows.append(dict(
                column=column, atom=atom, side=sides[i], reference_mass=reference_masses[i],
                tolerance=width, band_width=band, n_valid_real=r.size, n_valid_synth=s.size,
                real_mass=real_mass, synth_mass=synth_mass, mass_gap=synth_mass - real_mass,
                retention=synth_mass / real_mass if real_mass > 0 else np.nan,
                real_smear=real_smear, synth_smear=synth_smear, smear_gap=synth_smear - real_smear,
                real_leakage=real_leakage, synth_leakage=synth_leakage,
                leakage_gap=synth_leakage - real_leakage,
            ))

    details = pd.DataFrame(rows, columns=[
        "column", "atom", "side", "reference_mass", "tolerance", "band_width",
        "n_valid_real", "n_valid_synth", "real_mass", "synth_mass", "mass_gap", "retention",
        "real_smear", "synth_smear", "smear_gap", "real_leakage", "synth_leakage", "leakage_gap",
    ])
    errors = pd.DataFrame({
        "point_mass.mass_gap": details["mass_gap"].abs(),
        "point_mass.excess_smear": details["smear_gap"].clip(lower=0),
        "point_mass.excess_leakage": details["leakage_gap"].clip(lower=0),
    }, dtype=float)
    by_column = errors.groupby(details["column"], sort=False).mean()
    scores = {name: nanmean(by_column[name]) for name in SCORES}
    return MetricReport(scores=scores, details={"spikes": details})
