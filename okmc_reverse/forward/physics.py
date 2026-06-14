"""DFT-derived energetics for H-vacancy complexes in W (Ma et al., Acta Mater. 294 (2025) 121130).

All energies in eV, temperatures in K, frequencies in Hz, lengths in µm, diffusivities in µm²/s.
Numerical tables are transcribed from the paper si (refs/) and must be checked against it.
"""
from __future__ import annotations
import csv
from functools import lru_cache
from importlib import resources

from . import constants as constants

EH_MIGRATION: float = 0.21      # eV, interstitial H migration barrier in W (ZPE-corrected)
H_D0_UM2_S: float = 1.9e5       # µm²/s, H diffusion prefactor (Heinola & Ahlgren 2010); 1.9e-7 m²/s
A0_NM: float = 0.3173           # W lattice constant (Ma et al. 2025 si: 3.173 Å)


@lru_cache(maxsize=1)
def _binding_vac_table() -> dict[int, float]:
    out: dict[int, float] = {}
    text = resources.files("okmc_reverse.forward.data").joinpath("binding_vac.csv").read_text()
    for row in csv.reader(line for line in text.splitlines() if line and not line.startswith("#")):
        out[int(row[0])] = float(row[1])
    return out


def binding_energy_vac(n: int) -> float:
    """Binding energy (eV) of the nth vacancy to a Vac_{n-1} cluster."""
    return _binding_vac_table()[n]


import math

_NU_FLOOR_HZ: float = 1.0e11  # 0.1 THz floor outside the fitted E_b range


def attempt_freq_detrap(eb_no_zpe: float) -> float:
    """De-trapping attempt frequency (Hz) from the ref linear law (Fig. 2b)."""
    nu_thz = -14.42 * eb_no_zpe + 34.58
    return max(nu_thz, _NU_FLOOR_HZ / constants.THZ) * constants.THZ


def arrhenius_rate(nu: float, energy_ev: float, T: float) -> float:
    """Thermally activated rate (1/s): nu * exp(-E / (kB T))."""
    return nu * math.exp(-energy_ev / (constants.KB_EV * T))


@lru_cache(maxsize=1)
def _binding_H_table() -> dict[tuple[int, int], float]:
    out: dict[tuple[int, int], float] = {}
    text = resources.files("okmc_reverse.forward.data").joinpath("binding_H.csv").read_text()
    for row in csv.reader(line for line in text.splitlines() if line and not line.startswith("#")):
        out[(int(row[0]), int(row[1]))] = float(row[2])
    return out


def has_binding_H(n: int, m: int) -> bool:
    return (n, m) in _binding_H_table()


def binding_energy_H(n: int, m: int) -> float:
    """Binding energy (eV) of the mth H atom to a Vac_n H_{m-1} cluster (Table S4)."""
    return _binding_H_table()[(n, m)]


def detrap_energy(n: int, m: int) -> float:
    """H de-trapping energy (eV) from a Vac_n H_m cluster = binding + migration barrier."""
    return binding_energy_H(n, m) + EH_MIGRATION


@lru_cache(maxsize=None)
def max_H(n: int) -> int:
    """Largest H occupancy m tabulated for a Vac_n cluster."""
    ms = [m for (nn, m) in _binding_H_table() if nn == n]
    if not ms:
        raise KeyError(f"no H binding entries for Vac_{n}")
    return max(ms)


def h_diffusivity(T: float) -> float:
    """Interstitial H diffusivity in W (µm²/s) at temperature T (K)."""
    return arrhenius_rate(H_D0_UM2_S, EH_MIGRATION, T)


KB_EV = constants.KB_EV  # re-export for convenience


def KB_EV_T(T: float) -> float:
    """Returns kB*T in eV — convenience for rate expressions."""
    return constants.KB_EV * T


VACANCY_MIGRATION_E: float = 1.66   # eV (Table S2)
VAC_NU0_THZ: float = 6.0            # THz (C in C*D^{1-n})
VAC_NU_DECAY: float = 1000.0        # D in C*D^{1-n}


@lru_cache(maxsize=None)
def vacancy_attempt_freq(n: int) -> float:
    """Vacancy-cluster migration attempt frequency (Hz), Table S2: C*D^{1-n}."""
    return VAC_NU0_THZ * constants.THZ * VAC_NU_DECAY ** (1 - n)


@lru_cache(maxsize=8192)
def vacancy_migration_rate(n: int, T: float) -> float:
    """3D migration hop rate (1/s) of a Vac_n cluster at temperature T (memoised: pure in n,T)."""
    return arrhenius_rate(vacancy_attempt_freq(n), VACANCY_MIGRATION_E, T)


def redhead_peak_temperature(E_ev: float, nu_hz: float, beta_k_s: float,
                             T_lo: float = 200.0, T_hi: float = 3000.0) -> float:
    """First-order (Polanyi-Wigner/Redhead) TDS peak temperature (K).
    Solves E/(kB T^2) = (nu/beta) exp(-E/(kB T)) by bisection."""
    def g(T: float) -> float:
        kT = constants.KB_EV * T
        return E_ev / (constants.KB_EV * T * T) - (nu_hz / beta_k_s) * math.exp(-E_ev / kT)
    lo, hi = T_lo, T_hi               # g(lo) > 0 (LHS dominates), g(hi) < 0 (RHS dominates)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
