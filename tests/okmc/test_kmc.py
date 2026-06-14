import numpy as np
import okmc_reverse.forward.physics as P
from okmc_reverse.okmc.box import Box
from okmc_reverse.okmc.cluster import VacancyCluster, cluster_radius_nm
from okmc_reverse.okmc.kmc import run_isothermal, run_ramp, tds_spectrum, HOP_LENGTH_NM
from okmc_reverse.forward.protocol import Stage


def test_single_cluster_msd():
    n_hops = 400
    disps = []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        box = Box(1e6, 1e6, 1e6)  # effectively unbounded -> no surface/PBC effects
        c = VacancyCluster(5e5, 5e5, 5e5, 1)
        out = run_isothermal([c], box, T=900.0, max_hops=n_hops, rng=rng,
                             top_absorbing=False, enable_clustering=False)
        cc = out["clusters"][0]
        disps.append((cc.x - 5e5)**2 + (cc.y - 5e5)**2 + (cc.z - 5e5)**2)
    msd = np.mean(disps)
    expected = n_hops * HOP_LENGTH_NM**2
    assert abs(msd - expected) / expected < 0.15   # ~7% s.e. over 200 seeds


def test_two_clusters_merge_and_conserve():
    rng = np.random.default_rng(3)
    box = Box(20.0, 20.0, 200.0)
    # place two clusters essentially on top of each other -> must merge on first hop
    a = VacancyCluster(10.0, 10.0, 100.0, 3)
    b = VacancyCluster(10.0, 10.0, 100.0, 4)
    out = run_isothermal([a, b], box, T=900.0, max_hops=5, rng=rng, top_absorbing=False)
    assert len(out["clusters"]) == 1
    assert out["clusters"][0].n == 7        # 3 + 4 vacancies conserved
    assert out["n_merges"] == 1


def test_merge_sums_hydrogen():
    rng = np.random.default_rng(7)
    box = Box(20.0, 20.0, 200.0)
    a = VacancyCluster(10.0, 10.0, 100.0, 3); a.m = 2
    b = VacancyCluster(10.0, 10.0, 100.0, 4); b.m = 5
    out = run_isothermal([a, b], box, T=900.0, max_hops=5, rng=rng, top_absorbing=False)
    assert len(out["clusters"]) == 1
    assert out["clusters"][0].n == 7 and out["clusters"][0].m == 7   # H carried through merge


def test_total_vacancies_conserved_without_surface():
    rng = np.random.default_rng(4)
    box = Box(15.0, 15.0, 150.0)
    clusters = [VacancyCluster(rng.uniform(0, 15), rng.uniform(0, 15), rng.uniform(20, 130), 1)
                for _ in range(40)]
    v0 = sum(c.n for c in clusters)
    out = run_isothermal(clusters, box, T=1000.0, max_hops=5000, rng=rng, top_absorbing=False)
    assert sum(c.n for c in out["clusters"]) == v0     # no sink -> exact conservation
    assert len(out["clusters"]) <= 40                  # clustering only reduces count


def test_top_surface_absorbs_vacancies():
    rng = np.random.default_rng(5)
    box = Box(20.0, 20.0, 40.0)
    # mono-vacancies near the top surface, highly mobile -> some get absorbed
    clusters = [VacancyCluster(rng.uniform(0, 20), rng.uniform(0, 20), rng.uniform(0.5, 3.0), 1)
                for _ in range(60)]
    v0 = sum(c.n for c in clusters)
    out = run_isothermal(clusters, box, T=1000.0, max_hops=20000, rng=rng, top_absorbing=True)
    v1 = sum(c.n for c in out["clusters"])
    assert out["n_absorbed"] > 0
    assert v1 + out["n_absorbed"] <= v0        # absorbed monovacancies removed from inventory
    assert v1 < v0


def test_coarsening_increases_mean_size():
    rng = np.random.default_rng(6)
    box = Box(12.0, 12.0, 12.0)            # dense, small box -> frequent encounters
    clusters = [VacancyCluster(rng.uniform(0, 12), rng.uniform(0, 12), rng.uniform(0, 12), 1)
                for _ in range(120)]
    v0 = sum(c.n for c in clusters)
    out = run_isothermal(clusters, box, T=1100.0, max_hops=40000, rng=rng, top_absorbing=False)
    sizes = [c.n for c in out["clusters"]]
    assert sum(sizes) == v0                  # conserved
    assert np.mean(sizes) > 1.0              # coarsened
    assert max(sizes) >= 3


def test_single_H_detraps_and_desorbs_conserving():
    rng = np.random.default_rng(11)
    box = Box(6.0, 6.0, 6.0)                 # small -> H reaches a surface fast
    c = VacancyCluster(3.0, 3.0, 3.0, 3); c.m = 1     # Vac3 immobile, 1 H
    out = run_isothermal([c], box, T=1000.0, max_hops=200000, rng=rng,
                         top_absorbing=True, enable_H=True)
    trapped = sum(cc.m for cc in out["clusters"])
    assert trapped + len(out["desorbed"]) == 1        # hydrogen conserved
    assert len(out["desorbed"]) == 1                  # the lone H eventually desorbs


def test_hydrogen_conserved_two_clusters():
    rng = np.random.default_rng(12)
    box = Box(8.0, 8.0, 8.0)
    a = VacancyCluster(3.0, 4.0, 4.0, 5); a.m = 3
    b = VacancyCluster(5.0, 4.0, 4.0, 4); b.m = 2
    h0 = a.m + b.m
    out = run_isothermal([a, b], box, T=1000.0, max_hops=500000, rng=rng,
                         top_absorbing=True, enable_H=True)
    trapped = sum(cc.m for cc in out["clusters"])
    assert trapped + len(out["desorbed"]) == h0       # exact H conservation at all times


def test_hydrogen_conserved_when_H_bearing_cluster_absorbed_at_surface():
    # Regression: a mobile H-bearing Vac1 migrating into the top absorbing
    # surface must not silently drop its trapped H. Its H leaves through the
    # surface and is recorded as desorption, so H is conserved exactly.
    rng = np.random.default_rng(5)
    box = Box(20.0, 20.0, 40.0)
    clusters = []
    for _ in range(400):
        c = VacancyCluster(rng.uniform(0, 20), rng.uniform(0, 20),
                           rng.uniform(0.05, HOP_LENGTH_NM), 1)  # within one hop of surface
        c.m = 1
        clusters.append(c)
    h0 = sum(c.m for c in clusters)
    out = run_isothermal(clusters, box, T=1000.0, max_hops=20000, rng=rng,
                         top_absorbing=True, enable_H=True)
    trapped = sum(cc.m for cc in out["clusters"])
    assert out["n_absorbed"] > 0                          # absorption path exercised
    assert trapped + len(out["desorbed"]) == h0           # no H lost on surface absorption
    assert len(out["desorbed"]) > 0                        # surface-absorbed H counted as desorption


def test_n_retrap_counted():
    # two clusters very close together: a de-trapped H is likely to re-trap at the neighbour
    rng = np.random.default_rng(21)
    box = Box(60.0, 60.0, 400.0)            # surfaces far -> re-trap dominates over desorb
    a = VacancyCluster(30.0, 30.0, 200.0, 8); a.m = 4
    b = VacancyCluster(30.6, 30.0, 200.0, 8); b.m = 0
    out = run_isothermal([a, b], box, T=900.0, max_hops=200000, rng=rng,
                         top_absorbing=True, enable_H=True)
    assert "n_retrap" in out
    assert out["n_retrap"] >= 1             # at least one H hopped between the two clusters


def test_detrap_energy_is_binding_plus_migration():
    # OKMC standard: E_emit = binding + migration (= 0.21 eV for H)
    import okmc_reverse.forward.physics as P
    assert abs(P.detrap_energy(3, 1) - (P.binding_energy_H(3, 1) + P.EH_MIGRATION)) < 1e-12


def test_t_max_stops_the_loop():
    rng = np.random.default_rng(2)
    box = Box(20.0, 20.0, 200.0)
    # one mobile mono-vacancy; large max_hops but a tiny time budget must stop it early
    clusters = [VacancyCluster(10.0, 10.0, 100.0, 1) for _ in range(20)]
    out = run_isothermal(clusters, box, T=1200.0, max_hops=10_000_000, rng=rng,
                         top_absorbing=False, enable_clustering=False, t_max=1.0e-6)
    assert out["time_s"] <= 1.0e-6 * 1.5     # stopped near the budget, not at max_hops


def test_run_ramp_collects_desorption_with_temperature():
    rng = np.random.default_rng(3)
    box = Box(8.0, 8.0, 8.0)                       # small -> H desorbs
    clusters = [VacancyCluster(rng.uniform(0,8), rng.uniform(0,8), rng.uniform(0,8), 3)
                for _ in range(40)]
    for c in clusters:
        c.m = 1
    beta = 3.0 / 60.0
    stage = Stage("ramp", (1000.0 - 300.0)/beta, 300.0, 1000.0, beta, 0.0, {})
    out = run_ramp(clusters, box, stage, rng, n_T_steps=80, enable_clustering=False)
    assert len(out["desorbed"]) > 0
    # all desorption temperatures are within the ramp window
    assert all(300.0 <= T <= 1000.0 for (_t, T) in out["desorbed"])
    # H conserved: desorbed + still-trapped == initial 40
    trapped = sum(c.m for c in out["clusters"])
    assert trapped + len(out["desorbed"]) == 40


def test_tds_spectrum_shapes_and_rate():
    desorbed = [(1.0, 650.0)] * 10 + [(2.0, 660.0)] * 30 + [(3.0, 800.0)] * 5
    edges = np.arange(600.0, 901.0, 20.0)
    centers, rate = tds_spectrum(desorbed, beta=0.05, T_edges=edges)
    assert len(centers) == len(rate) == len(edges) - 1
    # the dominant bin is the one containing the 30 events at 660 K.
    # np.histogram is right-open: 660 falls in [660,680) -> center 670.0
    assert centers[int(np.argmax(rate))] == 670.0


def test_dilute_single_trap_peak_matches_polanyi_wigner():
    n, m = 4, 1
    E = P.detrap_energy(n, m)
    nu = P.attempt_freq_detrap(P.binding_energy_H(n, m))
    beta = 3.0 / 60.0
    T_analytic = P.redhead_peak_temperature(E, nu, beta)
    # 400 isolated single-H Vac4 clusters (immobile) just below the top surface:
    # de-trapped H sees the surface ~0.5 nm away vs neighbours ~7 nm away -> desorbs, no re-trap
    rng = np.random.default_rng(0)
    box = Box(200.0, 200.0, 60.0)
    clusters = []
    for _ in range(400):
        c = VacancyCluster(rng.uniform(0, 200), rng.uniform(0, 200), rng.uniform(0.3, 1.2), n)
        c.m = 1
        clusters.append(c)
    stage = Stage("ramp", (1000.0 - 300.0) / beta, 300.0, 1000.0, beta, 0.0, {})
    out = run_ramp(clusters, box, stage, rng, n_T_steps=140, enable_clustering=False)
    centers, rate = tds_spectrum(out["desorbed"], beta, np.arange(300.0, 1001.0, 12.0))
    peak_T = centers[int(np.argmax(rate))]
    assert len(out["desorbed"]) > 350                     # nearly all desorbed (little re-trap)
    assert abs(peak_T - T_analytic) < 0.07 * T_analytic   # within 7% of Polanyi-Wigner


def _peaks(centers, rate, frac=0.15):
    out = []
    for i in range(1, len(rate) - 1):
        if rate[i] > rate[i-1] and rate[i] >= rate[i+1] and rate[i] > frac * rate.max():
            out.append(centers[i])
    return out


def test_two_trap_energies_give_ordered_bimodal_tds():
    beta = 3.0 / 60.0
    rng = np.random.default_rng(1)
    box = Box(200.0, 200.0, 60.0)
    # Two distinct single-H de-trapping energies -> two ordered peaks.
    # Both populations carry exactly one H (m=1), so each maps to one well-defined
    # de-trap energy / Redhead peak (no multi-H cascade smearing the spectrum):
    #   low-energy  Vac1 H1  : E = 1.579 eV -> Redhead Tp ~ 509 K
    #   high-energy Vac13 H1 : E = 2.225 eV -> Redhead Tp ~ 730 K
    # (A multi-H trap such as Vac1 H10 would not give one low-T peak: its 10 H atoms
    # de-trap as a cascade of increasing binding energies from ~200 K up to ~510 K,
    # and its lowest-energy H desorb instantly at the 300 K ramp floor.)
    lowE = []
    for _ in range(250):
        c = VacancyCluster(rng.uniform(0,200), rng.uniform(0,200), rng.uniform(0.3,1.2), 1); c.m = 1
        lowE.append(c)
    highE = []
    for _ in range(250):
        c = VacancyCluster(rng.uniform(0,200), rng.uniform(0,200), rng.uniform(0.3,1.2), 13); c.m = 1
        highE.append(c)
    stage = Stage("ramp", (1000.0 - 300.0)/beta, 300.0, 1000.0, beta, 0.0, {})
    out = run_ramp(lowE + highE, box, stage, rng, n_T_steps=160, enable_clustering=False)
    centers, rate = tds_spectrum(out["desorbed"], beta, np.arange(300.0, 1001.0, 12.0))
    peaks = _peaks(centers, rate)
    assert len(peaks) >= 2
    # higher de-trapping energy (Vac13 H1) peaks at higher T than the low-energy trap
    assert max(peaks) - min(peaks) > 60.0
