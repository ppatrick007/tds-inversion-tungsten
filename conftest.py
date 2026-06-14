"""Pytest configuration.

Pin BLAS/OpenMP to a single thread before numpy is imported. The suite runs many small
CD ODE solves (and short OKMC runs); for these small arrays multi-threaded BLAS is pure
overhead, so single-threaded is ~5x faster per solve. conftest.py is imported by pytest
at startup, before any test module imports numpy, so this takes effect process-wide.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


def pytest_configure(config):
    """Register the ``slow`` marker (heavy multi-condition CD fits; ``-m 'not slow'`` to skip)."""
    config.addinivalue_line(
        "markers", "slow: heavy multi-condition CD forward fits (skip with -m 'not slow')")
