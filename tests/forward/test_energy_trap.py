# tests/forward/test_energy_trap.py
"""Explicit-energy CD trap (re-trapping-aware forward).

EnergyTrap supplies (edet, nu, density) directly so the CD forward can be driven by a
continuous de-trapping-energy spectrum (no (n,m) lookup, no quantization). These tests
validate the physics against the analytic Redhead first-order peak and check that the
re-trapping channel (the broad high-T tail) behaves like the existing Trap path: denser
traps -> hotter / broader desorption.
"""
import numpy as np

from okmc_reverse.forward import physics
from okmc_reverse.forward.cd import (
    Grid, Trap, EnergyTrap, solve_stage, tds_from_results, trap_jac_sparsity,
)
from okmc_reverse.forward.protocol import Stage


def _nu_of(E):
    """Attempt frequency for an explicit de-trapping energy E (eV).

    detrap_energy = binding + EH_MIGRATION, and attempt_freq_detrap takes the binding
    energy, so the binding energy is E - EH_MIGRATION.
    """
    return physics.attempt_freq_detrap(E - physics.EH_MIGRATION)


def _dilute_solve(traps, *, T0=300.0, T1=1000.0, beta=0.5, n_points=21, n_out=600,
                  length_um=0.5):
    """Mirror compare.cd_tds plumbing: dilute capture length c^(-1/3) (negligible
    re-trapping for a sparse trap), jacobian sparsity, traps start full."""
    stage = Stage("ramp", (T1 - T0) / beta, T0, T1, beta, 0.0, {})
    grid = Grid(length_um=length_um, n_points=n_points)
    total = sum(t.density_um3 for t in traps)
    capture_length_um = total ** (-1.0 / 3.0)
    jac = trap_jac_sparsity(n_points, len(traps))
    res = solve_stage(traps, grid, stage,
                      c_trap_init=[t.density_um3 for t in traps],
                      c_mobile_init=0.0, capture_length_um=capture_length_um,
                      jac_sparsity=jac, n_out=n_out)
    return tds_from_results([res])


def _peak_temps(T, f, frac=0.05):
    fmax = f.max()
    if fmax <= 0:
        return []
    idx = [i for i in range(1, len(f) - 1)
           if f[i] > f[i - 1] and f[i] > f[i + 1] and f[i] > frac * fmax]
    return sorted(T[i] for i in idx)


def test_energy_trap_single_peaks_at_redhead():
    """A single EnergyTrap(E, nu(E), c) desorbs at the analytic Redhead peak (few %).

    Uses a dilute trap (capture length = c^(-1/3)) so re-trapping is negligible and the
    CD reduces to first-order Polanyi-Wigner desorption, whose peak is the Redhead T.
    """
    beta = 0.5
    E = 1.58
    nu = _nu_of(E)
    c = 1.0e2  # dilute (capture length c^(-1/3) ~ 0.2 um) -> negligible re-trapping
    traps = [EnergyTrap(edet=E, nu=nu, density_um3=c)]
    T, rate = _dilute_solve(traps, beta=beta)
    peaks = _peak_temps(T, rate)
    assert len(peaks) == 1, f"expected one peak, got {peaks}"
    T_redhead = physics.redhead_peak_temperature(E, nu, beta)
    rel = abs(peaks[0] - T_redhead) / T_redhead
    assert rel < 0.03, f"peak {peaks[0]:.1f} K vs Redhead {T_redhead:.1f} K (rel {rel:.3f})"


def test_energy_trap_matches_equivalent_nm_trap():
    """An EnergyTrap built from (n,m)'s edet/nu reproduces the Trap path's curve.

    This pins the explicit-energy path to the existing (n,m) physics: when the energy
    and frequency are exactly those of Vac1H1, the two TDS curves must coincide.
    """
    n, m = 1, 1
    edet = physics.detrap_energy(n, m)
    nu = physics.attempt_freq_detrap(physics.binding_energy_H(n, m))
    c = 5.0e5
    T_nm, rate_nm = _dilute_solve([Trap(n, m, c)])
    T_e, rate_e = _dilute_solve([EnergyTrap(edet=edet, nu=nu, density_um3=c)])
    assert np.allclose(T_nm, T_e)
    assert np.allclose(rate_nm, rate_e, rtol=1e-10, atol=0.0)


def test_two_energy_traps_are_bimodal():
    """Two well-separated energies give a bimodal curve, ordered low-E -> low-T."""
    beta = 0.5
    E_lo, E_hi = 1.27, 1.90
    c = 1.0e2  # dilute -> each mode desorbs near its own first-order Redhead peak
    traps = [
        EnergyTrap(edet=E_lo, nu=_nu_of(E_lo), density_um3=c),
        EnergyTrap(edet=E_hi, nu=_nu_of(E_hi), density_um3=c),
    ]
    T, rate = _dilute_solve(traps, n_out=800)
    peaks = _peak_temps(T, rate)
    assert len(peaks) >= 2, f"expected bimodal, got peaks {peaks}"
    assert peaks[-1] - peaks[0] > 80.0, f"peaks too close: {peaks}"
    # each peak near its own Redhead temperature
    Tp_lo = physics.redhead_peak_temperature(E_lo, _nu_of(E_lo), beta)
    Tp_hi = physics.redhead_peak_temperature(E_hi, _nu_of(E_hi), beta)
    assert abs(peaks[0] - Tp_lo) < 0.05 * Tp_lo
    assert abs(peaks[-1] - Tp_hi) < 0.05 * Tp_hi


def test_retrapping_active_denser_is_hotter_and_broader():
    """Re-trapping channel is live: a denser EnergyTrap desorbs hotter and broader.

    The mean-field re-trapping rate is D/lambda^2 with lambda = c^(-1/3) (mean inter-trap
    spacing — the same dilute spatial regime compare.cd_tds uses). A denser trap has a
    shorter lambda, so re-captured H must escape repeatedly before reaching the surface:
    the desorption peak shifts up in temperature and the curve broadens. In the dilute
    limit re-trapping vanishes and the peak returns to the first-order Redhead value —
    exactly the behaviour the (n,m) Trap path exhibits and the origin of Fig.10b's broad
    high-T tail.
    """
    beta = 0.5
    E = 1.80
    nu = _nu_of(E)
    T0, T1, n_points = 300.0, 1500.0, 25
    stage = Stage("ramp", (T1 - T0) / beta, T0, T1, beta, 0.0, {})
    grid = Grid(length_um=0.5, n_points=n_points)

    def run(c):
        # physical capture length = mean inter-trap spacing (mirrors compare.cd_tds)
        capture_length_um = c ** (-1.0 / 3.0)
        traps = [EnergyTrap(edet=E, nu=nu, density_um3=c)]
        jac = trap_jac_sparsity(n_points, 1)
        res = solve_stage(traps, grid, stage, c_trap_init=[c], c_mobile_init=0.0,
                          capture_length_um=capture_length_um, jac_sparsity=jac, n_out=900)
        return tds_from_results([res])

    def peak_and_fwhm(T, f):
        i = int(np.argmax(f))
        half = 0.5 * f[i]
        above = np.where(f >= half)[0]
        fwhm = T[above[-1]] - T[above[0]] if len(above) >= 2 else 0.0
        return T[i], fwhm

    T_lo, f_lo = run(1.0e2)        # dilute -> first-order (Redhead) peak
    T_hi, f_hi = run(1.0e8)        # dense -> strong re-trapping
    p_lo, w_lo = peak_and_fwhm(T_lo, f_lo)
    p_hi, w_hi = peak_and_fwhm(T_hi, f_hi)
    # dilute limit sits at the Redhead peak (no re-trapping)
    T_redhead = physics.redhead_peak_temperature(E, nu, beta)
    assert abs(p_lo - T_redhead) < 0.03 * T_redhead
    # dense -> hotter and broader (re-trapping active)
    assert p_hi > p_lo + 50.0, f"denser should be hotter: {p_lo:.0f} -> {p_hi:.0f} K"
    assert w_hi > w_lo + 20.0, f"denser should be broader: fwhm {w_lo:.0f} -> {w_hi:.0f} K"
