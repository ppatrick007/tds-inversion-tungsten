import numpy as np
from okmc_reverse.data.noise import add_noise


def test_add_noise_nonneg_and_adds_variance():
    rng = np.random.default_rng(0)
    T = np.linspace(300, 1000, 80)
    clean = np.exp(-0.5 * ((T - 650) / 40) ** 2) * 100.0     # a gaussian peak
    noisy = add_noise(clean, rng)
    assert noisy.shape == clean.shape
    assert (noisy >= 0).all()                                # non-negative
    assert not np.allclose(noisy, clean)                     # noise actually added
    # mean roughly preserved (within 30% of the clean integral)
    assert abs(noisy.sum() - clean.sum()) / clean.sum() < 0.3


def test_add_noise_zero_input():
    out = add_noise(np.zeros(50), np.random.default_rng(1))
    assert (out >= 0).all()
