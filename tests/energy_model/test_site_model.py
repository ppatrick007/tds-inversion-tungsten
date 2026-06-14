# tests/energy_model/test_site_model.py
import numpy as np
from okmc_reverse.geometry import features as F
from okmc_reverse.geometry import lattice as L
from okmc_reverse.energy_model import site_model as SM

PARAMS = SM.OracleParams(c0=1.55, c1=0.37, c2=-0.16, c3=0.02, c4=0.15, c5=0.06)

def test_monovacancy_capacity_is_twelve():
    # an isolated vacancy has 6 external <100> faces * 2 H = 12 slots (matches DFT m_max for n=1)
    assert SM.cluster_capacity(frozenset({(0, 0, 0)})) == 12

def test_capacity_per_vacancy_drops_as_cluster_compacts():
    # a compact multi-vacancy cluster shares faces, so capacity per vacancy is below the
    # monovacancy's 12 (the mechanism behind the observed 12 -> ~2 H/vacancy DFT trend)
    big = F._greedy_compact(13)
    per_vac = SM.cluster_capacity(big) / 13.0
    assert per_vac < 12.0

def test_incremental_sequence_length_and_finiteness():
    cl = F._greedy_compact(4)
    seq = SM.incremental_binding(cl, m_max=12, params=PARAMS)   # 12 <= capacity, real fill regime
    assert len(seq) == 12
    assert np.all(np.isfinite(seq))

def test_crowding_lowers_later_fills():
    # positive crowding penalties make the incremental binding non-increasing overall
    cl = F._greedy_compact(6)
    seq = SM.incremental_binding(cl, m_max=13, params=PARAMS)
    assert seq[0] >= seq[-1]

def test_fill_is_deterministic():
    cl = F._greedy_compact(7)
    a = SM.incremental_binding(cl, m_max=10, params=PARAMS)
    b = SM.incremental_binding(cl, m_max=10, params=PARAMS)
    assert np.array_equal(a, b)

def test_detrap_energy_adds_migration():
    cl = F._greedy_compact(2)
    eb = SM.incremental_binding(cl, m_max=1, params=PARAMS)[0]
    assert abs(SM.detrap_from_binding(eb) - (eb + SM.EH_MIGRATION)) < 1e-12

def test_curvature_proxy_is_point_group_invariant():
    cl = set(F._greedy_compact(6))
    s = next(iter(cl))
    base = SM._curvature(s, cl)
    for op in L.OPS[:8]:
        rot = {L._apply(op, x) for x in cl}
        rs = L._apply(op, s)
        assert abs(SM._curvature(rs, rot) - base) < 1e-9
