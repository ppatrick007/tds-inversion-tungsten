import numpy as np
from okmc_reverse.okmc.box import Box

def test_minimum_image_wraps_xy_not_z():
    box = Box(Lx=10.0, Ly=10.0, Lz=100.0)
    p = np.array([0.5, 0.5, 5.0]); q = np.array([9.5, 0.5, 5.0])
    d = box.minimum_image_delta(p, q)
    assert np.isclose(d[0], 1.0)     # 0.5 -> 9.5 is -1.0 across the boundary
    assert np.isclose(d[1], 0.0)
    assert np.isclose(d[2], 0.0)

def test_distance_z_is_not_periodic():
    box = Box(10.0, 10.0, 100.0)
    p = np.array([0.0, 0.0, 1.0]); q = np.array([0.0, 0.0, 99.0])
    assert np.isclose(box.distance(p, q), 98.0)

def test_wrap_xy():
    box = Box(10.0, 10.0, 100.0)
    w = box.wrap_xy(np.array([12.0, -1.0, 50.0]))
    assert np.isclose(w[0], 2.0) and np.isclose(w[1], 9.0) and np.isclose(w[2], 50.0)
