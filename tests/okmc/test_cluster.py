import math
import numpy as np
from okmc_reverse.okmc.box import Box
from okmc_reverse.okmc.cluster import VacancyCluster, cluster_radius_nm, reaction_radius_nm, instantiate_clusters
from okmc_reverse.config.configuration import ClusterSpec, Configuration

def test_radius_monotonic():
    assert cluster_radius_nm(8) > cluster_radius_nm(1) > 0
    assert reaction_radius_nm(1, 1) > 2 * 0.0

def test_capture_radius_si_formula():
    a0 = 0.3173; omega = a0**3 / 2.0
    r0 = math.sqrt(3) * a0 / 4.0
    ws = lambda n: (3.0 * n * omega / (4.0 * math.pi)) ** (1.0/3.0)
    assert abs(cluster_radius_nm(1) - (r0 + 0.01)) < 1e-9          # n=1: shell diff is 0
    assert abs(cluster_radius_nm(10) - ((r0 + 0.01) + (ws(10) - ws(1)))) < 1e-9
    assert cluster_radius_nm(10) > cluster_radius_nm(1) > 0.0

def test_instantiate_sets_m():
    cfg = Configuration([ClusterSpec(3, 4, m=2)], depth_nm=50.0, area_nm2=400.0)
    clusters = instantiate_clusters(cfg, Box(20.0, 20.0, 50.0), np.random.default_rng(0))
    assert all(c.m == 2 for c in clusters) and len(clusters) == 4

def test_instantiate_counts_and_bounds():
    cfg = Configuration([ClusterSpec(1, 50), ClusterSpec(4, 5)], depth_nm=100.0, area_nm2=900.0)
    box = Box(30.0, 30.0, 100.0)
    rng = np.random.default_rng(1)
    clusters = instantiate_clusters(cfg, box, rng)
    assert len(clusters) == 55
    assert sum(c.n for c in clusters) == 50 * 1 + 5 * 4
    for c in clusters:
        assert 0.0 <= c.x < 30.0 and 0.0 <= c.y < 30.0 and 0.0 <= c.z <= 100.0
