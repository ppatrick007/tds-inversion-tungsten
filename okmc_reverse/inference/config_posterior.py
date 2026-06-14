# okmc_reverse/inference/config_posterior.py
"""theta_E posterior -> Vac_nH_m configuration posterior, with the
energy->config degeneracy made explicit.

The continuous-energy inverse (scripts/p6_energy_inverse.py) delivers a posterior over the
de-trapping-energy spectrum theta_E (K=2 Gaussian modes, each (E_center, E_width, log10_conc)
plus a re-trapping depth). The ultimate target is a posterior over the
vacancy-hydrogen configuration Vac_nH_m. That last hop is fundamentally many-to-one:

  detrap_energy(n,m) = binding_energy_H(n,m) + EH_MIGRATION

is not injective -- many tabulated (n,m) cells share the same de-trapping energy to within the
experiment's ~0.03 eV resolution (see scripts.p6_energy_inverse.degenerate_configs and
tests/inference/test_energy_degeneracy.py). A single TDS curve constrains only the energy of a
mode and that mode's total trap concentration; it carries no information about which specific
(n,m) cell, nor how the concentration splits among the coincident cells.

What this module does (and does not claim)
------------------------------------------
For each ABC theta_E draw, for each of the K=2 energy modes:
  1. read the mode's de-trapping energy E_mode and its concentration c = 10**log_c;
  2. find the degenerate candidate cells via degenerate_configs(E_mode, tol);
  3. spread c uniformly over those candidate cells -- because the within-degeneracy split is
     unidentified from a single TDS curve, the only assumption-light choice is the
     uniform one (uninformative): each cell of a mode receives c / (number of candidates).
Accumulating over draws and modes yields a posterior over (n,m) cell occupancy, from which we
derive:
  - the marginal posterior over vacancy size n (mean +/- credible interval);
  - the total trap concentration per mode (the identifiable quantity);
  - the per-cell candidate weights (the set-valued, non-identifiable reconstruction).

The returned dict carries an explicit ``set_valued=True`` flag and splits ``identifiable``
(energy + total concentration of each mode) from ``non_identifiable`` (the specific (n,m) cell
and the within-degeneracy split). The breadth of the n-marginal is degeneracy-broadening, i.e.
irreducible ill-posedness of the energy->config map, not measurement noise.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..forward import physics

# the K=2 (E, log_c) pairs of theta_E, in THETA_E_NAMES order. Mirrors energy_spectrum._MODE_KEYS
# but only the columns this module needs (energy + concentration); kept local so importing this
# module stays torch-free and does not require the scripts package.
THETA_E_NAMES = ["E_low",  "w_low",  "log_c_low",
                 "E_high", "w_high", "log_c_high", "depth_nm"]
_MODE_E_LOGC = [("E_low", "log_c_low"), ("E_high", "log_c_high")]

#: Plain-language statement of the un-identified within-degeneracy split.
SPLIT_ASSUMPTION = (
    "Each energy mode's total trap concentration is spread uniformly over the degenerate "
    "(n,m) candidate cells, because the within-degeneracy split is unidentified from a single "
    "TDS curve (uninformative / scope). Only the de-trapping energy and the per-mode "
    "Total concentration are identifiable; the specific (n,m) cell is not."
)


def degenerate_configs(E: float, tol: float = 0.03):
    """All tabulated Vac_nH_m cells whose detrap_energy is within `tol` eV of `E`.

    Local copy of scripts.p6_energy_inverse.degenerate_configs so this module has no dependency
    on the scripts package. Returns a list of (n, m, detrapE) sorted by |detrapE - E| (closest
    first); empty if nothing is within `tol` (it never fabricates a candidate).
    """
    cands = []
    for (n, m) in physics._binding_H_table():
        e = physics.detrap_energy(n, m)
        if abs(e - E) <= tol:
            cands.append((n, m, e))
    cands.sort(key=lambda t: abs(t[2] - E))
    return cands


def theta_E_samples_to_config_posterior(abc_samples, *, tol: float = 0.03) -> dict:
    """Map an ABC theta_E posterior to a Vac_nH_m configuration posterior with explicit degeneracy.

    Parameters
    ----------
    abc_samples : array (N, 7)
        Accepted ABC theta_E draws, columns in ``THETA_E_NAMES`` order
        ([E_low, w_low, log_c_low, E_high, w_high, log_c_high, depth_nm]).
    tol : float
        Energy resolution (eV) within which (n,m) cells are treated as degenerate. The same
        ~0.03 eV the rest of P6 uses.

    Returns
    -------
    dict with:
      ``set_valued`` (bool, always True)            -- this is a set-valued reconstruction;
      ``split_assumption`` (str)                    -- the uniform within-degeneracy split, stated;
      ``identifiable`` / ``non_identifiable`` (str) -- what the curve does / does not constrain;
      ``mode_total_conc`` (array, K)                -- per-mode mean total concentration mapped to
                                                       cells (atomic fraction, the identifiable quantity);
      ``mode_total_raw`` (array, K)                 -- per-mode mean raw total (mapped + unmapped);
      ``mode_unmapped_frac`` (array, K)             -- fraction of each mode's mass that fell within
                                                       `tol` of no tabulated cell (excluded);
      ``per_mode_candidates`` (list of K lists)     -- each [(n,m,weight,E_med)...] for that mode;
      ``cells`` (list)                              -- pooled [(n,m,weight,E)...] over all modes
                                                       (weights are mean concentration per cell);
      ``cell_weight`` (dict (n,m)->weight)          -- the same, keyed by cell;
      ``n_values`` (array)                          -- sorted support of vacancy size n;
      ``n_marginal`` (array)                        -- normalized posterior P(n) over n_values;
      ``n_mean`` / ``n_lo`` / ``n_hi`` (float)      -- mean and 90% credible interval of n;
      ``tol`` (float)                               -- the energy tolerance used.

    Mass conservation (on the mapped support): ``sum(cell weights) == sum(mode_total_conc)`` -- the
    uniform spread only redistributes each mode's mapped total concentration among its degenerate
    cells, never creating or destroying mass. The n-marginal is built by weighting each size by the
    concentration assigned to its cells, so a heavily-populated mode dominates P(n) -- as it should.

the breadth of P(n) is the irreducible energy->config degeneracy, not noise. Draws
    whose mode energy lands within `tol` of no tabulated cell contribute nothing (no fabrication):
    their concentration is excluded rather than placed, so "mass conservation exact" holds only on
    the mapped support. The excluded amount is reported per mode as ``mode_unmapped_frac`` (and
    ``mode_total_raw`` is the raw mapped+unmapped total) so the dropped mass is visible, not silent.
    """
    S = np.asarray(abc_samples, dtype=float)
    if S.ndim != 2 or S.shape[1] != len(THETA_E_NAMES):
        raise ValueError(
            f"abc_samples must be (N, {len(THETA_E_NAMES)}) in THETA_E_NAMES order; got {S.shape}"
        )
    N = S.shape[0]
    col = {n: i for i, n in enumerate(THETA_E_NAMES)}
    K = len(_MODE_E_LOGC)

    # --- accumulate concentration onto (n,m) cells, per mode and pooled --------------------------
    # cell_conc_sum[mode][(n,m)] accumulates the uniform-split concentration over the N draws.
    cell_conc_sum = [defaultdict(float) for _ in range(K)]
    mode_total_sum = np.zeros(K)             # summed total concentration per mode (over draws)
    mode_E_vals = [[] for _ in range(K)]     # per-mode energies (for reporting E_med per cell)

    for s in S:
        for mi, (kE, kc) in enumerate(_MODE_E_LOGC):
            E_mode = float(s[col[kE]])
            c = 10.0 ** float(s[col[kc]])
            mode_total_sum[mi] += c
            mode_E_vals[mi].append(E_mode)
            cands = degenerate_configs(E_mode, tol=tol)
            if not cands:
                #: energy lands on no tabulated cell -> no fabricated config. The mode's
                # concentration is not distributed (it is "lost" from the cell pool), so to keep
                # mass conservation we must also remove it from the mode total we report. Track the
                # distributed amount separately:
                continue
            share = c / len(cands)            # Uniform split (the unidentified, scope)
            for (n, m, _e) in cands:
                cell_conc_sum[mi][(n, m)] += share

    # mean (over draws) per-mode total concentration that was actually distributed to cells.
    # (Equals the raw mode mean unless some draws had an energy with no tabulated cell.)
    mode_distributed = np.array([sum(cell_conc_sum[mi].values()) / N for mi in range(K)])
    # Raw per-mode mean total (mapped + unmapped) and the unmapped fraction -- the concentration of
    # draws whose mode energy fell within `tol` of no tabulated (n,m) cell, so it could not be
    # placed without fabricating a config. "Mass conservation exact" applies to the mapped support
    # only; this fraction quantifies what is excluded (was previously dropped silently).
    mode_total_raw = mode_total_sum / N
    mode_unmapped_frac = np.where(
        mode_total_raw > 0.0, 1.0 - np.divide(mode_distributed, mode_total_raw,
                                              out=np.zeros_like(mode_distributed),
                                              where=mode_total_raw > 0.0), 0.0)

    # --- per-mode candidate lists (mean weight per cell) + pooled cell list ----------------------
    per_mode_candidates = []
    cell_weight = defaultdict(float)
    for mi in range(K):
        E_med = float(np.median(mode_E_vals[mi])) if mode_E_vals[mi] else float("nan")
        cands = []
        for (n, m), tot in sorted(cell_conc_sum[mi].items()):
            w = tot / N                       # mean concentration assigned to this cell by this mode
            cands.append((n, m, w, E_med))
            cell_weight[(n, m)] += w
        # sort each mode's candidates by descending weight then (n,m) for a stable readable order
        cands.sort(key=lambda t: (-t[2], t[0], t[1]))
        per_mode_candidates.append(cands)

    cells = [(n, m, w, _pooled_cell_energy(n, m)) for (n, m), w in sorted(cell_weight.items())]

    # --- marginal posterior over vacancy size n --------------------------------------------------
    size_weight = defaultdict(float)
    for (n, m), w in cell_weight.items():
        size_weight[n] += w
    n_values = np.array(sorted(size_weight.keys()), dtype=int)
    if n_values.size:
        n_w = np.array([size_weight[n] for n in n_values], dtype=float)
        n_marginal = n_w / n_w.sum()
        n_mean = float(np.sum(n_values * n_marginal))
        n_lo, n_hi = _weighted_credible_interval(n_values, n_marginal, cred=0.90)
    else:
        n_marginal = np.array([])
        n_mean = n_lo = n_hi = float("nan")

    return {
        "set_valued": True,
        "split_assumption": SPLIT_ASSUMPTION,
        "identifiable": (
            "The de-trapping energy of each mode and that mode's total trap concentration "
            "(reported as mode_total_conc) are constrained by the TDS curve."
        ),
        "non_identifiable": (
            "Which specific Vac_nH_m cell carries each mode, and how the mode concentration "
            "splits among the degenerate cells, are not constrained by a single TDS curve. The "
            "n-marginal breadth is degeneracy-broadening (irreducible ill-posedness), not noise."
        ),
        "mode_total_conc": mode_distributed,        # mapped: distributed over tabulated cells
        "mode_total_raw": mode_total_raw,            # raw per-mode mean total (mapped + unmapped)
        "mode_unmapped_frac": mode_unmapped_frac,    # fraction with no tabulated (n,m) cell (excluded)
        "per_mode_candidates": per_mode_candidates,
        "cells": cells,
        "cell_weight": dict(cell_weight),
        "n_values": n_values,
        "n_marginal": n_marginal,
        "n_mean": n_mean,
        "n_lo": float(n_lo),
        "n_hi": float(n_hi),
        "tol": float(tol),
        "n_draws": int(N),
        "K": int(K),
    }


def _pooled_cell_energy(n: int, m: int) -> float:
    """The tabulated detrap_energy of a cell (reported alongside its pooled weight)."""
    return float(physics.detrap_energy(n, m))


def _weighted_credible_interval(values, weights, cred: float = 0.90):
    """Central `cred` credible interval of a discrete weighted distribution over `values`.

    Returns (lo, hi) as the smallest/largest `values` whose cumulative weight brackets the
    central `cred` mass. With a single occupied value lo==hi (a delta); the n-marginal test
    asserts hi>lo precisely because the degeneracy keeps multiple sizes occupied.
    """
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    order = np.argsort(v)
    v, w = v[order], w[order]
    cdf = np.cumsum(w)
    qlo, qhi = 0.5 * (1.0 - cred), 0.5 * (1.0 + cred)
    lo = v[int(np.searchsorted(cdf, qlo, side="left"))]
    hi = v[min(int(np.searchsorted(cdf, qhi, side="left")), len(v) - 1)]
    return float(lo), float(hi)
