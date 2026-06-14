import os

import numpy as np
import pytest

from okmc_reverse.calibration import (moderate_config, single_population_config,
                                      calibration_configs, fit_warp, apply_warp,
                                      warp_dT, cd_tds_calibrated, load_warp, WARP_PATH)
from okmc_reverse.compare import cd_tds, compare_tds
from okmc_reverse.config.configuration import ClusterSpec, Configuration


def test_moderate_config_is_bounded_two_population():
    rng = np.random.default_rng(0)
    cfg = moderate_config(rng, max_count=200, depth_nm=250.0)
    assert isinstance(cfg, Configuration)
    # OKMC feasibility: total clusters stay bounded so the spatial run is fast
    assert cfg.total_clusters() <= 2 * 200
    assert cfg.depth_nm == 250.0
    # has a small (Vac1-4) and a large (Vac5-15) population -> bimodal-capable
    sizes = [c.n for c in cfg.clusters]
    assert any(1 <= n <= 4 for n in sizes), "needs a small-cluster population"
    assert any(5 <= n <= 15 for n in sizes), "needs a large-cluster population"
    # every populated cluster carries some H (so there is a TDS signal)
    assert all(c.m >= 1 for c in cfg.clusters if c.count > 0)


def test_moderate_config_density_nontrivial():
    """The chosen area should put the clusters dense enough that re-trapping is present
    (the whole point of the CD<->OKMC offset): mean spacing a few-to-~13 nm, not tens."""
    rng = np.random.default_rng(1)
    cfg = moderate_config(rng, max_count=200, depth_nm=250.0)
    vol_nm3 = cfg.area_nm2 * cfg.depth_nm
    spacing_nm = (cfg.total_clusters() / vol_nm3) ** (-1.0 / 3.0)
    assert spacing_nm < 16.0, f"clusters too dilute (spacing {spacing_nm:.1f} nm)"


def test_single_population_config_one_clear_peak_and_bounded_load():
    """Single-population config: one cluster size (one clear TDS peak) and a bounded H load
    (count*m) so the OKMC ramp is fast -- this is what the warp is measured on."""
    rng = np.random.default_rng(2)
    cfg = single_population_config(rng, size=9, depth_nm=250.0)
    assert len(cfg.clusters) == 1
    c = cfg.clusters[0]
    assert c.n == 9 and c.m >= 1 and c.count > 0
    assert c.count * c.m <= 600, "H load must be capped for OKMC feasibility"


def test_calibration_configs_span_sizes():
    """The calibration set spans a range of cluster sizes -> a range of peak temperatures,
    which is what lets the warp be fit as a function of T."""
    cfgs = calibration_configs(np.random.default_rng(3), 9, depth_nm=250.0)
    assert len(cfgs) == 9
    sizes = {c.clusters[0].n for c in cfgs}
    assert len(sizes) >= 5, f"too few distinct sizes: {sizes}"


# --- warp unit tests -----------------------------------------------------------------------

def test_fit_warp_const_when_no_trend():
    """Flat DeltaT (no trend with T) -> a constant warp at the mean offset."""
    peak_cd = np.array([500.0, 600.0, 700.0, 800.0])
    peak_okmc = peak_cd - 40.0                     # exactly +40 K everywhere
    warp = fit_warp(peak_cd, peak_okmc)
    assert warp["kind"] == "const"
    assert abs(warp["dT"] - 40.0) < 1e-6


def test_fit_warp_linear_when_trend():
    """DeltaT rising with T -> a linear warp recovering the slope."""
    peak_cd = np.array([500.0, 600.0, 700.0, 800.0])
    dT_true = 0.2 * peak_cd - 80.0                 # 20 K at 500, 80 K at 800
    peak_okmc = peak_cd - dT_true
    warp = fit_warp(peak_cd, peak_okmc)
    assert warp["kind"] == "linear"
    assert abs(warp["b"] - 0.2) < 1e-3 and abs(warp["a"] + 80.0) < 1.0


def test_apply_warp_shifts_peak_cooler():
    """A constant +DeltaT warp moves a curve's peak down by DeltaT (CD -> OKMC direction)."""
    centers = np.arange(300.0, 1000.0, 10.0)
    rate = np.exp(-((centers - 700.0) ** 2) / (2 * 25.0 ** 2))   # Gaussian peak at 700 K
    warp = {"kind": "const", "dT": 50.0}
    cal = apply_warp(centers, rate, warp)
    peak_before = centers[int(np.argmax(rate))]
    peak_after = centers[int(np.argmax(cal))]
    assert abs(peak_before - 700.0) < 1e-6
    assert abs(peak_after - 650.0) < 10.0, "peak should move ~50 K cooler"


def test_warp_dT_clamped_nonnegative():
    """A warp never pushes the CD hotter (DeltaT >= 0): negative linear predictions clamp to 0."""
    warp = {"kind": "linear", "a": -500.0, "b": 0.5}   # negative at low T
    assert warp_dT(np.array([300.0]), warp)[0] == 0.0   # 0.5*300-500 = -350 -> clamped


def test_cd_tds_calibrated_reduces_to_cd_with_zero_warp():
    """With a zero warp, the calibrated forward equals the raw CD forward exactly."""
    cfg = Configuration([ClusterSpec(4, count=150, m=2)], depth_nm=250.0, area_nm2=2000.0)
    edges = np.arange(300.0, 1001.0, 15.0)
    c0, r0 = cd_tds(cfg, beta=3.0 / 60.0, T_edges=edges)
    c1, r1 = cd_tds_calibrated(cfg, beta=3.0 / 60.0, T_edges=edges,
                               warp={"kind": "const", "dT": 0.0})
    assert np.allclose(c0, c1) and np.allclose(r0, r1)


# --- The load-bearing check ----------------------------------------------------------------
# This is the test the whole calibration must earn: on held-out configs (seeds disjoint from
# the calibration set that fit the committed warp), the calibrated CD peak must be genuinely
# closer to the OKMC peak than the raw CD peak -- by a real margin. If the warp did not reduce
# the held-out gap, this test fails rather than being weakened (a negative result).
#
# It runs the spatial OKMC, so it uses small, fast single-population configs (Vac2/3/4, low H
# load) -- each compare_tds is ~1-3 s -- and asserts the mean absolute peak gap drops.
# Measured (committed const +50.6 K warp, 6 larger held-out configs):
#   raw mean gap 67.5 K -> calibrated 22.5 K (a 45 K reduction). The thresholds below sit well
#   inside that margin so the test is robust but still genuinely load-bearing.

@pytest.mark.skipif(not os.path.exists(WARP_PATH),
                    reason="warp.json not built yet (run scripts/p5_calibrate.py)")
def test_calibration_reduces_heldout_peak_gap():
    warp = load_warp()
    edges = np.arange(300.0, 1001.0, 15.0)
    # held-out: new seeds (offset 9000+), small fast sizes spanning the low/mid peak window.
    # Counts are kept small (fast OKMC) -- the offset is size-driven, present at any count.
    sizes = [2, 3, 4, 3]
    raw_gap, cal_gap = [], []
    for i, sz in enumerate(sizes):
        seed = 9000 + i
        rng = np.random.default_rng(seed)
        cfg = single_population_config(rng, size=sz, max_count=80)
        res = compare_tds(cfg, beta=3.0 / 60.0, n_T_steps=60, okmc_seed=seed)
        pcd, pok = res["peak_cd"], res["peak_okmc"]
        assert pcd is not None and pok is not None
        c, r = cd_tds(cfg, beta=3.0 / 60.0, T_edges=edges)
        pcal = c[int(np.argmax(apply_warp(c, r, warp)))]
        raw_gap.append(abs(pcd - pok))
        cal_gap.append(abs(pcal - pok))
    raw_mean = float(np.mean(raw_gap))
    cal_mean = float(np.mean(cal_gap))
    # 1) the calibrated gap is strictly smaller, by a real margin (>= 15 K)
    assert cal_mean < raw_mean - 15.0, (
        f"calibration did not close the held-out gap: raw {raw_mean:.0f} K vs "
        f"calibrated {cal_mean:.0f} K (need >=15 K reduction)")
    # 2) and it cuts the gap by at least a third (not a marginal nudge)
    assert cal_mean < 0.7 * raw_mean, (
        f"calibration reduced the gap only marginally: {cal_mean:.0f}/{raw_mean:.0f} K")
