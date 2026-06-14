"""Low-dimensional theta <-> Configuration mapping and priors (the SBI inverse target).

Two-population parameterisation: a small-cluster population (low de-trapping energy ->
low-T TDS peak) and a large-cluster population (high binding -> high-T peak). Independent
concentrations let the two populations balance their H content, which is what produces a
genuinely bimodal TDS (a single log-normal cannot; verified empirically — the large
population otherwise dominates by H count). Each population is a single representative
vacancy size; H per cluster comes from its fill level, capped by the DFT max_H(n).
"""
from __future__ import annotations
import numpy as np
from ..forward import physics
from .configuration import ClusterSpec, Configuration

THETA_NAMES = ["log10_C_small", "size_small", "fill_small",
               "log10_C_large", "size_large", "fill_large", "depth_nm"]
THETA_BOUNDS = {
    "log10_C_small": (-4.0, -2.0),    # small-cluster vacancy atomic fraction (log10)
    "size_small": (1.0, 4.0),         # small-cluster size (Vac_1..4)
    "fill_small": (0.3, 1.3),         # small-cluster H/Vac fill
    "log10_C_large": (-4.5, -2.5),    # large-cluster vacancy atomic fraction (typically fewer)
    "size_large": (5.0, 15.0),        # large-cluster size (Vac_5..15)
    "fill_large": (0.3, 1.3),         # large-cluster H/Vac fill
    "depth_nm": (200.0, 1500.0),      # box depth
}
N_MAX = 15                            # capped by Table S4 (max_H defined for n<=15)
AREA_NM2 = 100.0 * 100.0
_RHO_W_NM3 = 2.0 / (physics.A0_NM ** 3)   # W atoms per nm^3 (bcc: 2 atoms / a0^3)


def sample_prior(rng) -> np.ndarray:
    return np.array([rng.uniform(*THETA_BOUNDS[name]) for name in THETA_NAMES])


def _population_spec(log10_C: float, size: float, fill: float, depth: float):
    """One ClusterSpec for a population (or [] if it has no clusters/H)."""
    n = int(round(np.clip(size, 1, N_MAX)))
    n_vac = (10.0 ** log10_C) * AREA_NM2 * depth * _RHO_W_NM3
    count = int(round(n_vac / n))
    if count <= 0:
        return []
    m = min(int(round(fill * n)), physics.max_H(n))
    while m > 0 and not physics.has_binding_H(n, m):
        m -= 1
    return [ClusterSpec(n, count, m)]


def theta_to_config(theta) -> Configuration:
    """Map theta to a Configuration with a small-cluster + large-cluster population.

    Each population's vacancy budget comes from its concentration, placed at its
    representative size; H per cluster from its fill, capped by max_H(n). The two
    independent concentrations let the populations balance (the lever for bimodality)."""
    th = dict(zip(THETA_NAMES, theta))
    depth = float(th["depth_nm"])
    specs = (_population_spec(th["log10_C_small"], th["size_small"], th["fill_small"], depth)
             + _population_spec(th["log10_C_large"], th["size_large"], th["fill_large"], depth))
    return Configuration(specs, depth_nm=depth, area_nm2=AREA_NM2)
