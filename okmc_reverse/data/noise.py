"""Realistic TDS noise: calibration scale jitter + Poisson counting + baseline."""
from __future__ import annotations
import numpy as np


def add_noise(rate, rng, *, scale_jitter: float = 0.05, baseline_frac: float = 0.01,
              counts_scale: float = 2000.0):
    rate = np.asarray(rate, float)
    peak = float(rate.max()) if rate.size and rate.max() > 0 else 1.0
    scaled = rate * (1.0 + rng.normal(0.0, scale_jitter))                  # calibration jitter
    counts = np.maximum(scaled, 0.0) / peak * counts_scale                 # -> pseudo-counts
    noisy = rng.poisson(counts).astype(float) / counts_scale * peak        # counting noise
    noisy = noisy + rng.normal(0.0, baseline_frac * peak, size=noisy.shape)  # baseline
    return np.maximum(noisy, 0.0)
