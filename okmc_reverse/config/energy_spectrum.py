# okmc_reverse/config/energy_spectrum.py
"""Continuous de-trapping-energy-spectrum parameterization + forward (P6).

The discrete (n,m) theta (parameterization.py) quantizes the very de-trapping energies
we infer from a TDS curve: an infinitesimal size/fill change either rounds to the same
(n,m) cell (no curve change) or snaps to a different cell (a finite step). TDS, however,
encodes the de-trapping-energy spectrum continuously, so that quantization is a modeling
artefact, not physics.

theta_E parameterizes the trap population directly in energy space: K=2 Gaussian modes
(low/high), each (E_center, E_width, log10_concentration), plus a re-trapping `depth_nm`.
Each mode is spread on a fine energy grid (E_GRID_LO..E_GRID_HI) as a normalized Gaussian
times its concentration; each populated grid bin becomes an `EnergyTrap(E_i, nu(E_i),
density_i)` with nu(E)=attempt_freq_detrap(E - EH_MIGRATION) (since detrap_energy = binding
+ migration and attempt_freq_detrap takes the binding energy). The CD forward plumbing
mirrors compare.cd_tds exactly (dilute capture length total^(-1/3), jac sparsity, traps
start full, grid length = depth/1000, np.interp onto bin centers); the only difference is
the trap list comes from theta_E_to_traps (explicit, continuous energies) instead of
config_to_cd_traps.

P6-fix (2026-06-06, after the Fig.10b fit was caught washing out the valley): K reverted
3 -> 2. The original "K=3" escalation was a mistake: a 9216-point grid scan of
this forward proved a simple K=2 (two equal dilute modes at ~1.6 / ~2.0 eV, w~0.07, log_c
~-5.5, depth ~800 nm) fits the real curve at active-R^2=0.97 with valley/peak=0.69 (real
0.67) -- a clean two-peak fit. The K=3 mid mode instead desorbed into the inter-peak valley
(~738 K) and filled it, and depth was wrongly clamped to <=500 nm (the good fit needs ~800
nm: deeper traps give the high-T tail by diffusion without re-trapping filling the valley).
So re-trapping is genuinely weak for this near-first-order curve (the clean valley is the
evidence); the dilute regime is the physical one. Bounds below comfortably bracket the
grid-scan optimum with margin (genuine inference, not pinned to the answer).

Because the mode centers move the energy spectrum smoothly (no within-cell floor), the TDS
curve responds continuously and proportionally to theta_E — the anti-quantization property
(test_energy_spectrum.py::test_energy_tds_continuity_scales_with_perturbation).
"""
from __future__ import annotations
import numpy as np

from ..forward import cd, physics
from ..forward.protocol import Stage
from .parameterization import _RHO_W_NM3

# --- continuous theta_E (7-D, K=2 Gaussian energy modes + re-trapping depth) ---
# Bounds bracket the 9216-point grid-scan optimum (E_low 1.6, E_high 2.0, w 0.07, log_c -5.5,
# depth 800 -> active-R^2 0.97, valley/peak 0.69) with comfortable margin, so the inverse must
# genuinely find the fit rather than have it pinned by a too-tight prior. The ranges are also the
# physically sensible ones: H de-trapping from W vacancy/vacancy-cluster traps spans ~1.4-2.2 eV;
# the dilute log_c regime (re-trapping weak) is what this near-first-order curve (clean valley)
# demands; depth spans shallow near-surface to ~1.5 um (the high-T tail is diffusion-set).
THETA_E_NAMES = ["E_low",  "w_low",  "log_c_low",
                 "E_high", "w_high", "log_c_high", "depth_nm"]
_W_BOUNDS = (0.03, 0.12)        # Gaussian width (eV), same for both modes (grid optimum 0.07)
_LOGC_BOUNDS = (-6.5, -4.0)     # vacancy atomic fraction (log10) -- dilute regime (optimum -5.5)
THETA_E_BOUNDS = {
    "E_low":      (1.45, 1.75),   # low-T peak (~590 K); grid optimum E_low = 1.60 eV
    "w_low":      _W_BOUNDS,
    "log_c_low":  _LOGC_BOUNDS,
    "E_high":     (1.85, 2.20),   # high-T peak (~750 K); grid optimum E_high = 2.00 eV
    "w_high":     _W_BOUNDS,
    "log_c_high": _LOGC_BOUNDS,   # symmetric with the low mode -- the grid optimum is two equal
    #                              # dilute modes (no need for the old asymmetric sparser-high band)
    "depth_nm":   (200.0, 1500.0),  # box depth; grid optimum 800 nm (deeper -> diffusive high-T
    #                              # tail without re-trapping filling the valley). Restored from the
    #                              # wrongly-clamped [200,500] that excluded the good fit.
}

# the (E, w, log_c) triples present in THETA_E_NAMES, in order (drives the K-agnostic forward):
_MODE_KEYS = [("E_low", "w_low", "log_c_low"),
              ("E_high", "w_high", "log_c_high")]

# fine de-trapping-energy grid: spans both modes' bounds (+ a few widths of slack)
E_GRID_LO: float = 1.40
E_GRID_HI: float = 2.40
N_E_GRID: int = 41                 # ~0.025 eV resolution over [1.40, 2.40]
MAX_TRAPS: int = 24                # bound the ODE size (drop near-zero-mass bins)

# --- K=3 extension (2026-06-15, for the Wielunska external curve's ~490 K shallow peak) ----------
# The vacancy-focused K=2 prior (E_low floor 1.45 eV -> ~540 K at 3 K/min) cannot reach the ~490 K
# shallow peak of the Wielunska self-damaged-W spectrum. K=3 adds a third, shallower Gaussian mode
# (E_lo ~1.10-1.50 eV, below the vacancy floor -- a shallower trap, e.g. dislocation/grain-boundary
# or sub-monovacancy trapping) without modifying the K=2 parameterization, so the Ma pipeline and
# all its tests are untouched. The forward is K-agnostic: call energy_tds(..., names=THETA_E3_NAMES,
# mode_keys=_MODE_KEYS3, e_grid_bounds=E_GRID3). The middle/high modes keep the K=2 vacancy ranges.
THETA_E3_NAMES = ["E_lo",  "w_lo",  "log_c_lo",
                  "E_mid", "w_mid", "log_c_mid",
                  "E_hi",  "w_hi",  "log_c_hi", "depth_nm"]
_MODE_KEYS3 = [("E_lo", "w_lo", "log_c_lo"),
               ("E_mid", "w_mid", "log_c_mid"),
               ("E_hi", "w_hi", "log_c_hi")]
THETA_E3_BOUNDS = {
    "E_lo":  (1.10, 1.50), "w_lo":  _W_BOUNDS, "log_c_lo":  _LOGC_BOUNDS,   # Shallow (below vac floor)
    "E_mid": (1.45, 1.78), "w_mid": _W_BOUNDS, "log_c_mid": _LOGC_BOUNDS,   # monovacancy band
    "E_hi":  (1.85, 2.20), "w_hi":  _W_BOUNDS, "log_c_hi":  _LOGC_BOUNDS,   # vacancy-cluster band
    "depth_nm": (200.0, 1500.0),
}
E_GRID3 = (1.00, 2.40, 57)         # wider+finer grid so the shallow mode (E<1.40) is represented


def sample_prior_E3(rng) -> np.ndarray:
    """Sample the K=3 theta_E3 uniformly from THETA_E3_BOUNDS (in THETA_E3_NAMES order)."""
    return np.array([rng.uniform(*THETA_E3_BOUNDS[name]) for name in THETA_E3_NAMES])

# W-atom number density expressed per µm^3 (atomic-fraction concentration -> µm^-3 density):
# a log10 atomic fraction `log_c` maps to density_um3 = 10**log_c * _RHO_W_PER_UM3, the same
# convention as compare.config_to_cd_traps (count/box_volume = fraction * atoms_per_um3).
_RHO_W_PER_UM3: float = _RHO_W_NM3 * 1.0e9


def sample_prior_E(rng) -> np.ndarray:
    """Sample theta_E uniformly from THETA_E_BOUNDS (in THETA_E_NAMES order)."""
    return np.array([rng.uniform(*THETA_E_BOUNDS[name]) for name in THETA_E_NAMES])


def build_prior_E():
    """BoxUniform prior over THETA_E_BOUNDS, in THETA_E_NAMES order (for the energy-NPE).

    The discrete-(n,m) `npe.build_prior()` is hardcoded to the old `parameterization.THETA_BOUNDS`;
    theta_E has different bounds, so the energy-NPE must be trained with this prior (pass it as
    `train_npe(..., prior=build_prior_E())`) or the wrong support would clip/distort the posterior.
    Imported lazily so plain forward use of energy_spectrum stays torch-free.
    """
    import torch
    from sbi.utils import BoxUniform

    lo = torch.tensor([THETA_E_BOUNDS[n][0] for n in THETA_E_NAMES], dtype=torch.float32)
    hi = torch.tensor([THETA_E_BOUNDS[n][1] for n in THETA_E_NAMES], dtype=torch.float32)
    return BoxUniform(low=lo, high=hi)


def _mode_density_on_grid(e_grid: np.ndarray, center: float, width: float,
                          log_c: float) -> np.ndarray:
    """A single Gaussian energy mode's per-bin density (µm^-3) on `e_grid`.

    The mode's total density is 10**log_c * _RHO_W_PER_UM3 (its vacancy atomic fraction).
    It is distributed over the grid as a normalized Gaussian(E; center, width), so the mode
    mass is conserved as `center`/`width` move continuously — the source of the continuity.
    """
    w = max(float(width), 1e-6)
    g = np.exp(-0.5 * ((e_grid - center) / w) ** 2)
    s = g.sum()
    if s <= 0.0:                       # center far outside the grid -> nearest bin
        g = np.zeros_like(e_grid)
        g[int(np.argmin(np.abs(e_grid - center)))] = 1.0
        s = 1.0
    total_density = (10.0 ** float(log_c)) * _RHO_W_PER_UM3
    return total_density * g / s


def theta_E_to_traps(theta_E, *, names=None, mode_keys=None, e_grid_bounds=None) -> list:
    """Map a continuous theta_E to a list of explicit-energy `EnergyTrap`s.

    Each of the K Gaussian modes (the (E, w, log_c) triples in `mode_keys`) is spread over the
    fine energy grid; per-bin densities are summed across modes, the lowest-mass bins are dropped
    so len(traps) <= MAX_TRAPS (keeps the CD ODE fast), and each surviving bin becomes
    EnergyTrap(edet=E_i, nu=attempt_freq_detrap(E_i - EH_MIGRATION), density_um3=dens_i).

    ``names``/``mode_keys``/``e_grid_bounds`` default to the K=2 parameterization (THETA_E_NAMES,
    _MODE_KEYS, (E_GRID_LO, E_GRID_HI, N_E_GRID)). Pass the K=3 set (THETA_E3_NAMES, _MODE_KEYS3,
    E_GRID3) to forward the K=3 extension without touching the K=2 pipeline -- the loop is K-agnostic.
    """
    if names is None:
        names = THETA_E_NAMES
    if mode_keys is None:
        mode_keys = _MODE_KEYS
    g_lo, g_hi, g_n = e_grid_bounds if e_grid_bounds is not None else (E_GRID_LO, E_GRID_HI, N_E_GRID)
    th = dict(zip(names, np.asarray(theta_E, dtype=float)))
    e_grid = np.linspace(g_lo, g_hi, g_n)
    dens = np.zeros_like(e_grid)
    for kE, kw, kc in mode_keys:
        dens = dens + _mode_density_on_grid(e_grid, th[kE], th[kw], th[kc])

    # keep only bins with non-negligible mass, then cap to the MAX_TRAPS densest bins
    floor = 1e-6 * dens.max() if dens.max() > 0 else 0.0
    keep = np.where(dens > floor)[0]
    if keep.size == 0:
        keep = np.array([int(np.argmax(dens))])
    if keep.size > MAX_TRAPS:
        order = keep[np.argsort(dens[keep])[::-1]]   # densest first
        keep = np.sort(order[:MAX_TRAPS])

    # Mass conservation: dropping the low-mass tail/over-MAX_TRAPS bins would otherwise lose a
    # little Gaussian mass, silently contradicting the "mass conserved" parameterisation. Rescale
    # the kept-bin densities so their sum equals the full intended mass (sum over all grid bins),
    # so each mode's total concentration is preserved exactly on the retained support.
    total_all = float(dens.sum())
    kept_dens = dens[keep].astype(float)
    total_kept = float(kept_dens.sum())
    if total_kept > 0.0 and total_all > 0.0:
        kept_dens = kept_dens * (total_all / total_kept)

    traps = []
    for i, d_i in zip(keep, kept_dens):
        E = float(e_grid[i])
        nu = physics.attempt_freq_detrap(E - physics.EH_MIGRATION)
        traps.append(cd.EnergyTrap(edet=E, nu=nu, density_um3=float(d_i)))
    return traps


def energy_tds(theta_E, *, beta: float, T_edges, cd_n_points: int = 12, warp=None,
               names=None, mode_keys=None, e_grid_bounds=None):
    """Continuous-energy CD TDS for theta_E, binned onto T_edges -> (centers, rate).

    Mirrors compare.cd_tds plumbing exactly (dilute capture length total^(-1/3); jacobian
    sparsity; traps start full c_trap_init; grid length_um = depth_nm/1000; np.interp the
    CD surface flux onto the bin centers). The only difference is the trap list comes from
    theta_E_to_traps (explicit continuous energies) instead of config_to_cd_traps.

    ``warp`` : optional fitted CD<->OKMC temperature warp (calibration.load_warp()). When given,
    the curve is shifted cooler by DeltaT(T) via calibration.apply_warp -- the same ~50 K CD-hot
    correction P5 applies through cd_tds_calibrated (the mean-field CD over-counts re-trapping, so
    its de-trapping peaks sit ~50 K hot vs the OKMC gold standard). Default None keeps the raw
    cd_tds mirror byte-for-byte (so the existing tests are unaffected); the Fig.10b inversion
    passes the warp so its forward peaks line up with the real (cooler) curve. Caveats
    (same as P5): the warp was fit on (n,m) configs and is extrapolated to the energy spectrum.
    """
    if names is None:
        names = THETA_E_NAMES
    edges = np.asarray(T_edges, float)
    T0, T1 = float(edges[0]), float(edges[-1])
    stage = Stage("ramp", (T1 - T0) / beta, T0, T1, beta, 0.0, {})

    th = dict(zip(names, np.asarray(theta_E, dtype=float)))
    traps = theta_E_to_traps(theta_E, names=names, mode_keys=mode_keys, e_grid_bounds=e_grid_bounds)
    grid = cd.Grid(length_um=th["depth_nm"] / 1000.0, n_points=cd_n_points)
    total_density_um3 = sum(t.density_um3 for t in traps)
    capture_length_um = (total_density_um3 ** (-1.0 / 3.0)) if total_density_um3 > 0 \
        else cd.CAPTURE_LENGTH_UM
    jac = cd.trap_jac_sparsity(cd_n_points, len(traps)) if traps else None
    cd_res = cd.solve_stage(traps, grid, stage,
                            c_trap_init=[t.density_um3 for t in traps],
                            c_mobile_init=0.0, capture_length_um=capture_length_um,
                            jac_sparsity=jac)
    T_cd, rate_cd = cd.tds_from_results([cd_res])
    centers = 0.5 * (edges[:-1] + edges[1:])
    rate_binned = np.interp(centers, T_cd, rate_cd, left=0.0, right=0.0)
    if warp is not None:
        from ..calibration import apply_warp
        rate_binned = apply_warp(centers, rate_binned, warp)
    return centers, rate_binned
