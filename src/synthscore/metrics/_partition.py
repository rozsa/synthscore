"""Reference-fitted, versioned partitions for opt-in pair diagnostics."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd

from ..schema import TableSchema


@dataclass(frozen=True)
class Partition:
    mode: str
    edges: dict[str, tuple[float, ...]]
    atoms: dict[str, tuple[float, ...]]
    fingerprint: str

    def encode(self, tables, schema):
        """Use a common codebook, retaining every observed categorical label."""
        out = [{} for _ in tables]
        labels = {}
        for c in schema.numerical:
            edges, atoms = np.asarray(self.edges[c]), np.asarray(self.atoms[c])
            intervals = [-np.inf, *edges, np.inf]
            lab = [
                f"interval:[{float(a)!r},{float(b)!r}) excluding atoms"
                for a, b in pairwise(intervals)
            ]
            lab += [f"atom:{float(x)!r}" for x in atoms] + ["missing"]
            labels[c] = lab
            for table, dst in zip(tables, out, strict=True):
                x = table[c].to_numpy()
                code = np.searchsorted(edges, x, side="right")
                if atoms.size:
                    pos = np.searchsorted(atoms, x).clip(max=len(atoms) - 1)
                    hit = x == atoms[pos]
                    code[hit] = len(edges) + 1 + pos[hit]
                code[np.isnan(x)] = len(lab) - 1
                dst[c] = code
        for c in schema.categorical:
            values = pd.concat([t[c] for t in tables], ignore_index=True)
            codes, vocab = pd.factorize(values, sort=True)
            labels[c] = [f"category:{v}" for v in vocab]
            for dst, arr in zip(out, np.split(codes, np.cumsum([len(t) for t in tables])[:-1]), strict=True):
                dst[c] = arr
        return out, labels


def fit(reference, schema: TableSchema, *, bins=10, mode="atom_aware_v1", min_mass=0.05):
    """Fit on prepared reference only; numeric atoms use exact float equality."""
    if mode not in {"atom_aware_v1", "reference_quantile_v1"}:
        raise ValueError("unknown partition mode")
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 2:
        raise ValueError("bins must be an integer >= 2")
    if not 0 < min_mass <= 1:
        raise ValueError("min_mass must be in (0, 1]")
    edges, atoms = {}, {}
    for c in schema.numerical:
        x = reference[c].dropna().to_numpy()
        atom = np.array([], dtype=float)
        if mode == "atom_aware_v1" and x.size:
            values, counts = np.unique(x, return_counts=True)
            atom = values[(counts >= 2) & (counts / x.size >= min_mass)]
            if len(values) == 1:
                atom = values
        remainder = x[~np.isin(x, atom)]
        e = np.unique(np.quantile(remainder, np.linspace(0, 1, bins + 1)[1:-1])) if remainder.size else []
        edges[c] = tuple(map(float, e))
        atoms[c] = tuple(map(float, atom))
    # Open categorical support: observed labels need not be fitted or hashed.
    payload = (mode, list(schema.numerical), list(schema.categorical), bins, min_mass, edges, atoms)
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return Partition(mode, edges, atoms, fingerprint)
