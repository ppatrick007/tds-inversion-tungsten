import numpy as np
from okmc_reverse.config.configuration import ClusterSpec, Configuration
from okmc_reverse.compare import config_to_cd_traps, compare_tds
from okmc_reverse.okmc.box import Box
from okmc_reverse.okmc.cluster import VacancyCluster
from okmc_reverse.okmc.kmc import run_isothermal


def test_cd_tds_returns_curve():
    from okmc_reverse.compare import cd_tds
    cfg = Configuration([ClusterSpec(4, count=200, m=1)], depth_nm=200.0, area_nm2=120.0*120.0)
    edges = np.arange(300.0, 1001.0, 15.0)
    centers, rate = cd_tds(cfg, beta=3.0/60.0, T_edges=edges)
    assert len(centers) == len(rate) == len(edges) - 1
    assert rate.max() > 0.0                       # a real desorption peak
    assert 400.0 < centers[int(np.argmax(rate))] < 900.0


def test_config_to_cd_traps_density_and_levels():
    cfg = Configuration([ClusterSpec(4, count=200, m=1)], depth_nm=200.0, area_nm2=100.0*100.0)
    traps = config_to_cd_traps(cfg)
    assert len(traps) == 1                                  # m=1 -> one level
    vol_um3 = 100.0 * 100.0 * 200.0 / 1e9
    assert abs(traps[0].density_um3 - 200.0 / vol_um3) / (200.0 / vol_um3) < 1e-9
    assert traps[0].n == 4 and traps[0].m == 1
    # m=3 -> three levels at the same density
    cfg2 = Configuration([ClusterSpec(5, count=10, m=3)], depth_nm=100.0, area_nm2=900.0)
    assert len(config_to_cd_traps(cfg2)) == 3


def test_compare_dilute_cd_and_okmc_agree():
    # dilute single-trap (Vac4 H1): both models ~ first-order Polanyi-Wigner -> peaks agree
    cfg = Configuration([ClusterSpec(4, count=200, m=1)], depth_nm=200.0, area_nm2=120.0*120.0)
    res = compare_tds(cfg, beta=3.0/60.0, n_T_steps=70, okmc_seed=0)
    assert res["peak_okmc"] is not None and res["peak_cd"] is not None
    assert 450.0 < res["peak_okmc"] < 800.0
    assert 450.0 < res["peak_cd"] < 800.0
    # dilute: the two peaks agree within 15%
    assert abs(res["peak_okmc"] - res["peak_cd"]) < 0.15 * res["peak_cd"]
    assert res["wasserstein"] >= 0.0


def test_retrapping_increases_superlinearly_with_concentration():
    """Spatial re-trapping physics: at fixed depth, the total number of FPKMC re-trapping
    events rises super-linearly with trap concentration -- a de-trapped H re-traps more
    times before escaping when traps are more numerous/closer. This is the robust,
    regime-independent content of Ma et al.'s N_re-trap ~ (d/l)^3 law (Fig. 5a).

    Scope: the exact (d/l)^3 exponent is a large-d/l, dilute-regime result
    (d ~ µm, d/l ~ hundreds). In this tractable small-d/l box (d/l ~ a few) the effective
    exponent is sweep-dependent -- ~1.6 vs concentration, ~2.5 vs depth -- and does not
    collapse to 3. A quantitative (d/l)^3 match in the paper's
    regime needs µm-depth runs and is deferred. The desorption kinetics are anchored
    quantitatively elsewhere (P2d Polanyi-Wigner peak, 0.92%); this test pins the
    spatial re-trapping trend, which the OKMC reproduces robustly.
    """
    d = L = 60.0
    counts = [50, 100, 200, 400]
    nret = []
    for nc in counts:
        rng = np.random.default_rng(7 + nc)
        cl = [VacancyCluster(rng.uniform(0, L), rng.uniform(0, L), rng.uniform(4.0, d - 4.0), 6)
              for _ in range(nc)]
        for c in cl:
            c.m = 1
        out = run_isothermal(cl, box=Box(L, L, d), T=850.0, max_hops=2_000_000, rng=rng,
                             top_absorbing=True, enable_H=True, enable_clustering=False,
                             stop_when_no_H=True)
        nret.append(out["n_retrap"])
    assert all(nret[i] < nret[i + 1] for i in range(len(nret) - 1))   # monotonic in concentration
    slope = float(np.polyfit(np.log(counts), np.log(nret), 1)[0])
    assert slope > 1.2     # super-linear (measured ~1.4-1.7 across seeds; robust)
