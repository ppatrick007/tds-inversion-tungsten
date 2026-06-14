import numpy as np
from okmc_reverse.okmc.box import Box
from okmc_reverse.okmc.cluster import VacancyCluster
from okmc_reverse.okmc.fpkmc import walk_on_spheres

def test_no_clusters_always_desorbs():
    box = Box(10.0, 10.0, 20.0)
    for s in range(50):
        out = walk_on_spheres((5.0, 5.0, 10.0), [], box, 600.0, np.random.default_rng(s))
        assert out[0] == "desorb"

def test_close_to_single_cluster_mostly_traps():
    box = Box(40.0, 40.0, 400.0)            # surfaces far away
    c = VacancyCluster(20.0, 20.0, 200.0, 8)
    from okmc_reverse.okmc.cluster import cluster_radius_nm
    start = (20.0 + cluster_radius_nm(8) + 0.05, 20.0, 200.0)   # just outside capture radius
    traps = sum(walk_on_spheres(start, [c], box, 600.0, np.random.default_rng(s))[0] == "trap"
                for s in range(400))
    assert traps / 400 > 0.7                 # starting one skin out -> usually re-traps

def test_explicit_hop_desorbs_with_no_clusters():
    box = Box(6.0, 6.0, 6.0)
    from okmc_reverse.okmc.fpkmc import explicit_hop_walk
    for s in range(20):
        out = explicit_hop_walk((3.0, 3.0, 3.0), [], box, 600.0, np.random.default_rng(s))
        assert out[0] == "desorb"


def _split(method, start, clusters, box, n, **kw):
    a = b = des = 0
    for s in range(n):
        out = method(start, clusters, box, 600.0, np.random.default_rng(1000 + s), **kw)
        if out[0] == "trap":
            if out[1] == 0:
                a += 1
            else:
                b += 1
        else:
            des += 1
    return a, b, des


def test_fpkmc_matches_explicit_hop_symmetric_two_clusters():
    # Fidelity gate: on a tiny system the
    # walk-on-spheres re-trap/desorb statistics must match the explicit-hop
    # reference within Monte-Carlo tolerance, and the explicit reference must
    # converge toward walk_on_spheres as its discrete step shrinks (proving WoS is
    # the correct continuum limit, not a coincidental match). Geometry is kept tiny
    # (4 nm box, two identical Vac_6 0.8 nm apart, surfaces 2 nm away) so the
    # explicit walk terminates fast at a faithful step.
    from okmc_reverse.okmc.fpkmc import explicit_hop_walk
    box = Box(4.0, 4.0, 4.0)
    A = VacancyCluster(1.6, 2.0, 2.0, 6)
    B = VacancyCluster(2.4, 2.0, 2.0, 6)
    start = (2.0, 2.0, 2.0)                 # midpoint of two identical clusters
    n = 800
    wa, wb, wd = _split(walk_on_spheres, start, [A, B], box, n)
    # explicit reference at a coarse and a faithfully-fine step
    ca, cb, cd = _split(explicit_hop_walk, start, [A, B], box, n, hop_nm=0.10)
    ea, eb, ed = _split(explicit_hop_walk, start, [A, B], box, n, hop_nm=0.03)

    w_trap, c_trap, e_trap = wa + wb, ca + cb, ea + eb

    # (1) each method is A/B symmetric (harmonic measure)
    assert abs(wa - wb) < 0.10 * n
    assert abs(ea - eb) < 0.10 * n
    # (2) the faithful explicit walk agrees with WoS on the trap-vs-desorb split
    #     within Monte-Carlo tolerance
    assert abs(w_trap - e_trap) < 0.10 * n
    # (3) the explicit reference converges toward WoS as its step shrinks: the
    #     finer walk is strictly closer to WoS than the coarse one. This is the
    #     load-bearing check that the residual gap is explicit-walk discretization
    #     (the continuum limit), not a WoS geometry/absorption error.
    assert abs(e_trap - w_trap) < abs(c_trap - w_trap)
