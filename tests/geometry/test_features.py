# tests/geometry/test_features.py
import numpy as np
from okmc_reverse.geometry import features as F

def test_rg_and_anisotropy_limits():
    # a single site: zero radius of gyration, zero anisotropy
    mono = frozenset({(0, 0, 0)})
    assert F.rg(mono) == 0.0
    # a compact symmetric octet (a 2x2x2 bcc motif) is near-isotropic: kappa2 small
    compact = frozenset({(0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2),
                         (2, 2, 0), (2, 0, 2), (0, 2, 2), (2, 2, 2)})
    # a straight chain along x is maximally anisotropic: kappa2 near 1
    chain = frozenset({(2 * i, 0, 0) for i in range(8)})
    assert F.kappa2(chain) > F.kappa2(compact)
    assert 0.0 <= F.kappa2(compact) <= 1.0
    assert 0.0 <= F.kappa2(chain) <= 1.0

def test_compactness_ratio_in_unit_interval():
    chain = frozenset({(2 * i, 0, 0) for i in range(6)})
    lam = F.lambda_compactness(chain)
    assert 0.0 < lam <= 1.0 + 1e-9       # compact reference / this Rg; chain -> well below 1
    assert lam < 0.9

def test_vacant_coord_fraction_range():
    # single site: no internal coordination
    assert F.vacant_coord_fraction(frozenset({(0, 0, 0)})) == 0.0
    # a real 1NN-connected compact cluster exercises the non-zero branch
    cl = F._greedy_compact(8)
    fr = F.vacant_coord_fraction(cl)
    assert 0.0 < fr <= 1.0

def test_feature_vector_keys_stable():
    cl = frozenset({(0, 0, 0), (1, 1, 1), (2, 2, 0)})
    fv = F.feature_vector(cl)
    assert set(fv) == {"lambda", "kappa2", "f_coord", "angle_mean", "angle_var"}
    assert all(np.isfinite(v) for v in fv.values())
