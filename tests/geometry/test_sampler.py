# tests/geometry/test_sampler.py
import numpy as np
from okmc_reverse.geometry import lattice as L
from okmc_reverse.geometry import sampler as S
from okmc_reverse.geometry import features as F  # used for the compactness monotonicity check

def test_grow_cluster_size_and_connectivity():
    rng = np.random.default_rng(0)
    cl = S.grow_cluster(7, eta=2.0, rng=rng)
    assert len(cl) == 7
    # connected: BFS over 1NN reaches every site
    start = next(iter(cl))
    seen, stack = {start}, [start]
    while stack:
        s = stack.pop()
        for nb in L.neighbors(s, 1):
            if nb in cl and nb not in seen:
                seen.add(nb)
                stack.append(nb)
    assert seen == set(cl)

def test_eta_increases_compactness_on_average():
    rng = np.random.default_rng(1)
    n = 12
    ramified = [F.rg(S.grow_cluster(n, eta=-2.0, rng=rng)) for _ in range(20)]
    compact = [F.rg(S.grow_cluster(n, eta=4.0, rng=rng)) for _ in range(20)]
    # higher eta -> more compact -> smaller radius of gyration on average
    assert np.mean(compact) < np.mean(ramified)

def test_sample_clusters_dedups_and_stratifies():
    rng = np.random.default_rng(2)
    out = S.sample_clusters([4, 5], [0.0, 3.0], per_cell=15, rng=rng)
    keys = [L.canonical(d["cluster"]) for d in out]
    assert len(keys) == len(set(keys))           # no duplicate shapes
    assert {d["n"] for d in out} == {4, 5}        # both sizes present
