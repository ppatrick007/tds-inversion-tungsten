# okmc_reverse/forward/examples.py
"""Reference-like trap populations and ramps for P1 validation."""
from .cd import Trap
from .protocol import Stage


def reference_like_traps():
    """A coarse trap set giving a bimodal TDS: a lower-E H site and a higher-E H site.

    The (Vac1H10, Vac3H5, Vac10H1) set does not produce a bimodal spectrum in 450-900 K under the slow 0.05 K/s
    reference ramp: Vac1H10 (Edet=0.42 eV) empties below the 400 K ramp start, while
    Vac3H5/Vac10H1 (Edet=1.58/2.0 eV) peak at/above ~910 K and merge via re-trapping.

    Chosen instead: Vac4H10 (Edet=1.17 eV) -> peak ~679 K and Vac5H5 (Edet=1.51 eV)
    -> peak ~857 K. Both peaks are interior to the ramp window, separated by ~180 K,
    and neither de-traps at the 400 K start (no startup transient). De-trapping
    energies are far enough apart that re-trapping does not merge the two peaks.
    """
    return [
        Trap(n=4, m=10, density_um3=2.0e6),   # lower de-trapping energy (~1.17 eV)
        Trap(n=5, m=5, density_um3=1.0e6),    # higher de-trapping energy (~1.51 eV)
    ]


def reference_ramp() -> Stage:
    """Isochronal ramp 400->1000 K at 3 K/min (=0.05 K/s), like the reference TDS."""
    beta = 3.0 / 60.0
    duration = (1000.0 - 400.0) / beta
    return Stage("ramp", duration, 400.0, 1000.0, beta, 0.0, {})
