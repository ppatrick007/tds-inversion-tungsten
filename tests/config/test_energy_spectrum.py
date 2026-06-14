# tests/config/test_energy_spectrum.py
"""Continuous de-trapping-energy-spectrum parameterization + forward.

theta_E is a 7-D, fully continuous parameterization (two Gaussian energy modes +
re-trapping depth). The point is the anti-quantization property the discrete (n,m)
theta lacked: a small theta_E perturbation moves the TDS curve a small amount that
scales with the perturbation (no within-(n,m)-cell step floor). These tests pin:
(a) theta_E_to_traps yields valid EnergyTraps (nu>0, density>0, energies in the grid);
(b) continuity — energy_tds is smooth in theta_E (the key property);
(c) bimodal-capable — two well-separated modes give two peaks.
"""
import numpy as np

from okmc_reverse.config.energy_spectrum import (
    THETA_E_NAMES, THETA_E_BOUNDS, sample_prior_E, theta_E_to_traps, energy_tds,
    E_GRID_LO, E_GRID_HI,
)
from okmc_reverse.forward.cd import EnergyTrap
from okmc_reverse.forward import physics


def _edges(T0=300.0, T1=1000.0, n=70):
    return np.linspace(T0, T1, n + 1)


def test_theta_E_dims_and_bounds():
    # K=2 modes (E,w,log_c) + depth -> 7-D (the K=3 P6-T3 escalation was reverted: a grid scan
    # proved K=2 fits the real curve at R^2=0.97; the mid mode had filled the inter-peak valley)
    assert len(THETA_E_NAMES) == 7
    rng = np.random.default_rng(0)
    for _ in range(200):
        th = sample_prior_E(rng)
        assert th.shape == (len(THETA_E_NAMES),)
        for v, name in zip(th, THETA_E_NAMES):
            lo, hi = THETA_E_BOUNDS[name]
            assert lo <= v <= hi


def test_sample_prior_E_deterministic():
    a = sample_prior_E(np.random.default_rng(7))
    b = sample_prior_E(np.random.default_rng(7))
    assert np.allclose(a, b)


def test_theta_E_to_traps_valid():
    """Every emitted trap is a valid EnergyTrap: nu>0, density>0, energy in the grid,
    and the bin count is bounded (<= ~24) to keep the ODE fast."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        th = sample_prior_E(rng)
        traps = theta_E_to_traps(th)
        assert 0 < len(traps) <= 24
        for t in traps:
            assert isinstance(t, EnergyTrap)
            assert t.nu > 0.0
            assert t.density_um3 > 0.0
            assert E_GRID_LO - 1e-9 <= t.edet <= E_GRID_HI + 1e-9
            # nu(E) follows the binding-energy law (edet - EH_MIGRATION)
            assert np.isclose(t.nu, physics.attempt_freq_detrap(t.edet - physics.EH_MIGRATION))


def test_energy_tds_continuity_scales_with_perturbation():
    """The key test: energy_tds is continuous in theta_E — a small theta_E step gives a
    small curve change that scales (~linearly) with the step size, not a quantized jump.

    This is the anti-quantization property the discrete (n,m) theta fundamentally lacked:
    there, an infinitesimal size/fill change either did nothing (rounded to the same (n,m))
    or snapped to a different cell (a finite step). In energy space the mode centers move
    the de-trapping-energy spectrum smoothly, so the curve responds proportionally.
    """
    edges = _edges()
    beta = 0.5
    rng = np.random.default_rng(11)
    th = sample_prior_E(rng)
    _, base = energy_tds(th, beta=beta, T_edges=edges)
    nrm = np.linalg.norm(base)
    assert nrm > 0

    # Perturb only the mode-center energies (the continuous knob the (n,m) theta lacked),
    # along a fixed unit direction, at a sequence of shrinking magnitudes.
    direction = np.zeros(len(THETA_E_NAMES))
    for _name in ("E_low", "E_high"):
        direction[THETA_E_NAMES.index(_name)] = 1.0
    direction /= np.linalg.norm(direction)

    eps = np.array([0.04, 0.02, 0.01, 0.005])
    diffs = []
    for e in eps:
        _, pert = energy_tds(th + e * direction, beta=beta, T_edges=edges)
        diffs.append(float(np.linalg.norm(pert - base)) / nrm)
    diffs = np.array(diffs)

    # (1) small: even the largest perturbation moves the curve modestly (not a wholesale jump)
    assert diffs[0] < 0.6, f"largest perturbation too disruptive: {diffs}"
    # (2) monotone decreasing: smaller step -> smaller change (no quantization plateau/step)
    assert np.all(np.diff(diffs) <= 1e-9), f"not monotone in step size: {diffs}"
    # (3) scales with the step: ratio of change tracks ratio of step (roughly linear),
    #     and crucially the change shrinks toward 0 as the step shrinks (a step floor would
    #     leave a finite plateau). Compare halving steps: change should roughly halve.
    ratio_step = eps[1] / eps[2]          # = 2.0
    ratio_diff = diffs[1] / max(diffs[2], 1e-12)
    assert 1.3 < ratio_diff < 3.0, f"change does not scale ~linearly with step: {ratio_diff}"
    # smallest step gives a genuinely small change (continuity toward 0)
    assert diffs[-1] < 0.08, f"smallest step not small -> quantization floor: {diffs}"


def test_energy_tds_continuity_no_step_under_tiny_change():
    """A tiny theta_E nudge gives a near-zero curve change (no discrete cell snap)."""
    edges = _edges()
    beta = 0.5
    th = sample_prior_E(np.random.default_rng(5))
    _, base = energy_tds(th, beta=beta, T_edges=edges)
    d = np.zeros(len(THETA_E_NAMES))
    d[THETA_E_NAMES.index("E_low")] = 1e-4
    _, near = energy_tds(th + d, beta=beta, T_edges=edges)
    rel = np.linalg.norm(near - base) / np.linalg.norm(base)
    assert rel < 1e-2, f"tiny nudge caused a non-tiny change ({rel}) -> quantization"


def test_energy_tds_bimodal_with_a_clean_valley_IN_PRIOR():
    """Bimodal-capable with a clean valley, using in-prior (grid-optimum) params.

    This is the params the 9216-point grid scan found best for the real Fig.10b curve: two
    equal, dilute energy modes (E 1.6 / 2.0 eV, w 0.07, log_c -5.5, depth 800 nm) -- all
    inside THETA_E_BOUNDS. In the dilute regime re-trapping is weak, so each mode desorbs as
    its own resolved peak and a genuine valley opens between them (the property the K=3 mid
    mode destroyed by desorbing into the valley). This both proves the parameterization spans
    clean two-peak curves and that it does so within the inference prior (no out-of-prior
    densities needed -- the fix for the earlier stale-docstring test).
    """
    edges = _edges(T0=300.0, T1=1000.0, n=58)
    beta = 3.0 / 60.0
    d = dict(zip(THETA_E_NAMES, np.zeros(len(THETA_E_NAMES))))
    d.update(E_low=1.60, w_low=0.07, log_c_low=-5.5,
             E_high=2.00, w_high=0.07, log_c_high=-5.5, depth_nm=800.0)
    th = np.array([d[n] for n in THETA_E_NAMES])
    # every value must be inside the inference prior (the whole point of this test)
    for n, v in zip(THETA_E_NAMES, th):
        lo, hi = THETA_E_BOUNDS[n]
        assert lo <= v <= hi, f"{n}={v} not in prior [{lo},{hi}]"
    centers, rate = energy_tds(th, beta=beta, T_edges=edges)
    fmax = rate.max()
    assert fmax > 0
    peaks = [i for i in range(1, len(rate) - 1)
             if rate[i] > rate[i - 1] and rate[i] > rate[i + 1] and rate[i] > 0.05 * fmax]
    assert len(peaks) >= 2, f"expected bimodal, got peaks at {centers[peaks]}"
    assert centers[peaks[-1]] - centers[peaks[0]] > 80.0
    # a clean valley: the dip between the two peaks falls well below the peaks (not a plateau)
    valley = rate[peaks[0]:peaks[-1] + 1].min()
    assert valley < 0.85 * min(rate[peaks[0]], rate[peaks[-1]]), \
        f"valley not clean (dip {valley:.3g} vs peaks) -> modes merged into a plateau"
