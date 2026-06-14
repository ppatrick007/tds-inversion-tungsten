# okmc_reverse/energy_model/calibrate.py
"""Least-squares calibration of the oracle to the real DFT incremental-binding table.

Loads okmc_reverse/forward/data/binding_H.csv (the 253 Ma-2025 entries), builds each n's
ground-state (compact) geometry, and fits the 6 oracle parameters so the simulated incremental
sequences match DFT. Reports RMSE and residual trends vs n / m / filling fraction —
the calibration quality is read off the real data, never assumed.
"""
from __future__ import annotations
import csv
from importlib import resources
import numpy as np
from scipy.optimize import least_squares

from ..geometry import features as F
from . import site_model as SM


def load_dft_table() -> dict[tuple[int, int], float]:
    """{(n, m): incremental Eb_eV} from the published binding_H.csv (comment lines skipped)."""
    text = resources.files("okmc_reverse.forward.data").joinpath("binding_H.csv").read_text()
    out: dict[tuple[int, int], float] = {}
    for row in csv.reader(line for line in text.splitlines() if line and not line.startswith("#")):
        out[(int(row[0]), int(row[1]))] = float(row[2])
    return out


def ground_state_geometry(n: int) -> frozenset:
    """The n-vacancy ground-state geometry used for calibration = the most-compact cluster."""
    return F._greedy_compact(n)


def _residuals(vec, keys, geoms, mmax, labels):
    p = SM.OracleParams.from_vec(vec)
    pred = np.empty(len(keys))
    for i, (n, m) in enumerate(keys):
        pred[i] = SM.incremental_binding(geoms[n], mmax[n], p)[m - 1]
    return pred - labels


def calibrate(table: dict | None = None, seed: int = 0) -> dict:
    """Fit oracle params to `table` (defaults to the real DFT table). Returns params + diagnostics."""
    table = load_dft_table() if table is None else table
    keys = sorted(table)
    labels = np.array([table[k] for k in keys], float)
    ns = sorted({n for (n, _) in keys})
    geoms = {n: ground_state_geometry(n) for n in ns}
    mmax = {n: max(m for (nn, m) in keys if nn == n) for n in ns}

    rng = np.random.default_rng(seed)
    x0 = np.array([1.4, -0.6, -0.1, 0.0, 0.2, 0.05]) + 0.01 * rng.standard_normal(SM.N_PARAMS)
    sol = least_squares(_residuals, x0, args=(keys, geoms, mmax, labels), method="lm")
    resid = sol.fun
    rmse = float(np.sqrt(np.mean(resid ** 2)))

    n_arr = np.array([n for (n, _) in keys], float)
    m_arr = np.array([m for (_, m) in keys], float)
    fill = np.array([m / mmax[n] for (n, m) in keys], float)
    slope_n = float(np.polyfit(n_arr, resid, 1)[0])
    slope_fill = float(np.polyfit(fill, resid, 1)[0])

    return {
        "params": SM.OracleParams.from_vec(sol.x),
        "rmse": rmse,
        "residual_slope_n": slope_n,
        "residual_slope_fill": slope_fill,
        "keys": keys,
        "residuals": resid,
        "n_arr": n_arr, "m_arr": m_arr, "fill": fill,
    }
