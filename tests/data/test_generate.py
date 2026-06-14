import numpy as np
from okmc_reverse.data.generate import generate_dataset, save_dataset, load_dataset


# A coarse CD grid keeps the suite fast; resolution is irrelevant to these
# shape/determinism/roundtrip assertions (the science is anchored in test_compare).
_NPTS = 8


def test_generate_dataset_shapes_and_determinism():
    edges = np.arange(300.0, 1001.0, 20.0)
    Theta, X, centers = generate_dataset(5, edges, np.random.default_rng(0), beta=3.0/60.0,
                                         cd_n_points=_NPTS)
    assert Theta.shape == (5, 7)
    assert X.shape == (5, len(edges) - 1)
    assert (X >= 0).all() and len(centers) == len(edges) - 1
    Theta2, X2, _ = generate_dataset(5, edges, np.random.default_rng(0), beta=3.0/60.0,
                                     cd_n_points=_NPTS)
    assert np.allclose(Theta, Theta2) and np.allclose(X, X2)     # seeded -> reproducible


def test_save_load_roundtrip(tmp_path):
    edges = np.arange(300.0, 1001.0, 25.0)
    Theta, X, centers = generate_dataset(3, edges, np.random.default_rng(3), noise=False,
                                         cd_n_points=_NPTS)
    p = tmp_path / "ds.npz"
    save_dataset(str(p), Theta, X, centers)
    Th2, X2, c2 = load_dataset(str(p))
    assert np.allclose(Th2, Theta) and np.allclose(X2, X) and np.allclose(c2, centers)


def test_dataset_curves_are_mostly_nontrivial():
    edges = np.arange(300.0, 1001.0, 15.0)
    _, X, _ = generate_dataset(10, edges, np.random.default_rng(5), beta=3.0/60.0,
                               cd_n_points=_NPTS, n_jobs=2)
    assert (X.max(axis=1) > 0).mean() > 0.6      # most samples carry a real desorption signal


def test_warp_shifts_dataset_peaks_cooler():
    """Routing generate_dataset through a warp moves the per-curve peak temperatures down
    (the CD<->OKMC calibration), while leaving theta untouched -- same seed, same theta."""
    edges = np.arange(300.0, 1001.0, 15.0)
    centers = 0.5 * (edges[:-1] + edges[1:])
    warp = {"kind": "const", "dT": 50.0}
    Th0, X0, _ = generate_dataset(8, edges, np.random.default_rng(11), beta=3.0/60.0,
                                  noise=False, cd_n_points=20)
    Th1, X1, _ = generate_dataset(8, edges, np.random.default_rng(11), beta=3.0/60.0,
                                  noise=False, cd_n_points=20, warp=warp)
    assert np.allclose(Th0, Th1)                              # warp does not touch theta
    has_peak = (X0.max(1) > 0) & (X1.max(1) > 0)
    p0 = centers[X0[has_peak].argmax(1)]
    p1 = centers[X1[has_peak].argmax(1)]
    # the calibrated peaks are cooler on average (and never hotter than raw)
    assert (p1 <= p0 + 1e-9).all()
    assert p1.mean() < p0.mean() - 10.0
