# tests/geometry/test_lattice.py
import itertools
import numpy as np
from okmc_reverse.geometry import lattice as L

def test_shell_counts_and_distances():
    # bcc: 8 first-neighbours at a*sqrt(3)/2, 6 second at a
    assert len(L.NN1) == 8
    assert len(L.NN2) == 6
    a = L.A_NM
    for off in L.NN1:
        d = np.linalg.norm(L.to_cart(off) - L.to_cart((0, 0, 0)))
        assert abs(d - a * np.sqrt(3) / 2) < 1e-9
    for off in L.NN2:
        d = np.linalg.norm(L.to_cart(off) - L.to_cart((0, 0, 0)))
        assert abs(d - a) < 1e-9

def test_parity_rule():
    assert L.is_site((0, 0, 0))
    assert L.is_site((1, 1, 1))
    assert L.is_site((2, 0, 0))
    assert not L.is_site((1, 0, 0))
    # every neighbour of a valid site is a valid site
    for off in L.NN1 + L.NN2:
        assert L.is_site((off[0], off[1], off[2]))

def test_canonical_invariant_under_ops_and_translation():
    cluster = frozenset({(0, 0, 0), (1, 1, 1), (2, 2, 0)})
    base = L.canonical(cluster)
    # invariant under translation by a lattice vector (one 1NN hop)
    shifted = frozenset((x + 1, y + 1, z + 1) for (x, y, z) in cluster)
    assert L.canonical(shifted) == base
    # invariant under every point-group op
    for op in L.OPS:
        rotated = frozenset(L._apply(op, s) for s in cluster)
        assert L.canonical(rotated) == base
    # a genuinely inequivalent shape has a different key.
    # nb: {(0,0,0),(1,1,1),(2,0,2)} is not a valid counter-example — it is the y<->z mirror of
    # `cluster` (op (x,y,z)->(x,z,y)) and so shares the key. Use a collinear 1NN chain, which the
    # bent `cluster` cannot map onto under any cubic op + translation.
    collinear = frozenset({(0, 0, 0), (1, 1, 1), (2, 2, 2)})
    assert L.canonical(collinear) != base
