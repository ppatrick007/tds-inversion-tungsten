# tests/forward/test_cd.py
import numpy as np

# NumPy 2.0 removed np.trapz (renamed to np.trapezoid); shim for plan compatibility.
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

from okmc_reverse.forward.cd import Grid, Trap, diffuse_only


def test_diffusion_conserves_mass_when_D_zero():
    grid = Grid(length_um=1.5, n_points=51)
    c0 = np.ones(grid.n_points)
    T, c = diffuse_only(grid, c0, D=0.0, duration_s=1.0, n_out=5)
    assert np.allclose(c[-1], c0)  # no diffusion -> unchanged


def test_diffusion_absorbing_surface_drains_hydrogen():
    grid = Grid(length_um=1.5, n_points=51)
    c0 = np.ones(grid.n_points)
    dz = grid.length_um / (grid.n_points - 1)
    total0 = c0.sum() * dz
    _, c = diffuse_only(grid, c0, D=1.0e3, duration_s=0.05, n_out=5)
    total_end = c[-1].sum() * dz
    assert total_end < total0           # surface drained some H
    assert (np.diff([row.sum() for row in c]) <= 1e-9).all()  # monotone non-increasing


# --- single trap, trapping/de-trapping, mass conservation ---
from okmc_reverse.forward.cd import solve_stage, CDResult
from okmc_reverse.forward.protocol import Stage


def test_single_trap_conserves_total_hydrogen():
    grid = Grid(length_um=0.5, n_points=21)
    traps = [Trap(n=1, m=1, density_um3=1.0e6)]
    # pre-fill: put all H in the trap, none mobile, reflective surface (cool hold)
    res = solve_stage(traps, grid, Stage("hold", 10.0, 500.0, 500.0, 0.0, 0.0, {}),
                      y0=None, c_trap_init=[0.5e6], c_mobile_init=0.0)
    dz = grid.dz
    h_total = (res.state_final.reshape(1 + len(traps), grid.n_points).sum(axis=0) * dz).sum()
    # Use the solver-integrated cumulative desorption (exact, adaptive-step) rather
    # than np.trapz of the coarsely-sampled flux, which cannot resolve sub-ns startup
    # transients and is non-conservative when a steep near-surface gradient exists.
    h_desorbed = res.desorbed[-1]
    h_initial = 0.5e6 * grid.n_points * dz
    assert abs(h_total + h_desorbed - h_initial) / h_initial < 1e-3


def test_desorption_is_mass_conserving_with_steep_initial_mobile_gradient():
    """Regression for the under-resolved sub-ns desorption transient.

    With a nonzero near-surface mobile profile and an absorbing surface, the
    instantaneous flux spikes to ~1e6/s and decays in <1 ns (mobile H is trapped
    almost instantly: k_trap = D/CAPTURE_LENGTH^2 ~ 3e11/s). The coarse t_eval grid
    cannot resolve that spike, so np.trapz(flux, t) over-counts the desorbed
    inventory by many orders of magnitude. The solver-integrated CDResult.desorbed
    must instead equal the true inventory loss (input = retained + desorbed).
    """
    grid = Grid(length_um=0.5, n_points=21)
    traps = [Trap(n=1, m=1, density_um3=1.0e6)]
    c_mobile_init = 10.0
    res = solve_stage(traps, grid, Stage("hold", 10.0, 500.0, 500.0, 0.0, 0.0, {}),
                      y0=None, c_trap_init=[0.0], c_mobile_init=c_mobile_init)
    dz, nz, k = grid.dz, grid.n_points, len(traps)
    h_initial = c_mobile_init * nz * dz
    h_retained = (res.state_final.reshape(1 + k, nz).sum(axis=0) * dz).sum()
    true_loss = h_initial - h_retained
    # exact integrated desorption matches the true inventory loss
    assert abs(res.desorbed[-1] - true_loss) / max(true_loss, 1e-30) < 1e-4
    # and full mass balance closes: input == retained + desorbed
    assert abs((h_retained + res.desorbed[-1]) - h_initial) / h_initial < 1e-6
    # the coarse-grid trapz integral is not trustworthy here (it grossly over-counts);
    # this documents why CDResult.desorbed exists.
    assert np.trapz(res.flux, res.time_s) > 100.0 * h_initial


def test_single_trap_gives_one_tds_peak_on_ramp():
    grid = Grid(length_um=0.5, n_points=21)
    traps = [Trap(n=1, m=1, density_um3=1.0e6)]
    res = solve_stage(traps, grid, Stage("ramp", 1167.0, 400.0, 1000.0, 0.514, 0.0, {}),
                      y0=None, c_trap_init=[1.0e6], c_mobile_init=0.0)
    # exactly one significant local maximum in the desorption-rate curve.
    # (A negligible ~1e-5*max startup transient at the first sample is excluded
    #  via the same 0.02*max significance threshold used for peak detection in
    #  later tasks; the physical TDS has a single peak.)
    f = res.flux
    significant = f[1:-1] > 0.02 * f.max()
    peaks = ((f[1:-1] > f[:-2]) & (f[1:-1] > f[2:]) & significant).sum()
    assert peaks == 1
    assert f.max() > 0


# --- multi-trap bimodal TDS, peaks ordered by de-trapping energy ---
from okmc_reverse.forward.cd import tds_from_results


def _peak_temps(T, f):
    idx = [i for i in range(1, len(f)-1) if f[i] > f[i-1] and f[i] > f[i+1] and f[i] > 0.02*f.max()]
    return sorted(T[i] for i in idx)


def test_two_traps_give_two_ordered_peaks():
    grid = Grid(length_um=0.5, n_points=21)
    # The (Vac1H10, Vac10H1) pair does not yield
    # two interior peaks in 400-1000 K — Vac1H10 (Edet=0.42) empties below the ramp
    # start and Vac10H1 (Edet=2.0) peaks above 1000 K (with re-trapping the effective
    # peak is far above the Redhead estimate). We pick a low-E/high-E H-site pair whose
    # de-trapping peaks both fall inside the ramp window: Vac1H5 (Edet=1.27) -> ~746 K,
    # Vac1H1 (Edet=1.58) -> ~901 K, separation ~155 K.
    traps = [Trap(1, 5, 5.0e5), Trap(1, 1, 5.0e5)]  # low-E and high-E
    res = solve_stage(traps, grid, Stage("ramp", 1167.0, 400.0, 1000.0, 0.514, 0.0, {}),
                      y0=None, c_trap_init=[5.0e5, 5.0e5], c_mobile_init=0.0, n_out=600)
    T, rate = tds_from_results([res])
    peaks = _peak_temps(T, rate)
    assert len(peaks) >= 2
    # higher de-trapping energy -> higher peak temperature
    assert peaks[-1] - peaks[0] > 80.0


# --- stateful multi-stage protocol (load -> ramp), state persists ---
from okmc_reverse.forward.cd import solve_protocol
from okmc_reverse.forward.protocol import Protocol


def test_protocol_threads_state_load_then_ramp():
    grid = Grid(length_um=0.5, n_points=21)
    traps = [Trap(5, 1, 1.0e6)]
    proto = Protocol(stages=[
        Stage("load", 200.0, 450.0, 450.0, 0.0, 1.0e3, {"source_um3_s": 50.0}),
        Stage("ramp", 1167.0, 400.0, 1000.0, 0.514, 0.0, {}),
    ])
    results = solve_protocol(traps, grid, proto, c_mobile_init=0.0)
    assert len(results) == 2
    # load filled the trap (final trapped > 0)
    nz, k = grid.n_points, len(traps)
    trapped_after_load = results[0].state_final.reshape(1 + k, nz)[1]
    assert trapped_after_load.max() > 0.0
    # ramp produced desorption
    import numpy as np
    assert np.trapz(results[1].flux, results[1].time_s) > 0.0


# --- P1 milestone — qualitative bimodal TDS at a reference-like condition ---
def test_p1_milestone_bimodal_in_reference_range():
    from okmc_reverse.forward.examples import reference_like_traps, reference_ramp
    grid = Grid(length_um=1.5, n_points=41)
    traps = reference_like_traps()
    res = solve_stage(traps, grid, reference_ramp(),
                      y0=None, c_trap_init=[t.density_um3 for t in traps],
                      c_mobile_init=0.0, n_out=800)
    T, rate = tds_from_results([res])
    peaks = _peak_temps(T, rate)
    assert len(peaks) >= 2
    assert all(450.0 < p < 900.0 for p in peaks)
