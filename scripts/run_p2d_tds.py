"""OKMC isochronal-ramp TDS from a small mixed cluster population."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from okmc_reverse.okmc.box import Box
from okmc_reverse.okmc.cluster import VacancyCluster
from okmc_reverse.okmc.kmc import run_ramp, tds_spectrum
from okmc_reverse.forward.protocol import Stage

rng = np.random.default_rng(0)
box = Box(200.0, 200.0, 60.0)
# Three single-H traps with distinct, well-resolved de-trapping energies, each
# mapping to one Polanyi-Wigner peak inside the 300-1000 K ramp window:
#   Vac1 H1  : E = 1.579 eV -> Tp ~ 509 K
#   Vac8 H1  : E = 1.850 eV -> Tp ~ 599 K
#   Vac13 H1 : E = 2.225 eV -> Tp ~ 730 K
# (Multi-H traps such as Vac1 H10 are avoided here: their lowest-energy H de-trap
# below the 300 K ramp floor and pile into the first bin, an edge artifact that
# both swamps the real structure and pins argmax to the start temperature.)
clusters = []
for spec_n, spec_m, count in [(1, 1, 400), (8, 1, 300), (13, 1, 300)]:
    for _ in range(count):
        c = VacancyCluster(rng.uniform(0,200), rng.uniform(0,200), rng.uniform(0.3,1.2), spec_n)
        c.m = spec_m
        clusters.append(c)
beta = 3.0 / 60.0
stage = Stage("ramp", (1000.0 - 300.0)/beta, 300.0, 1000.0, beta, 0.0, {})
out = run_ramp(clusters, box, stage, rng, n_T_steps=160, enable_clustering=False)
centers, rate = tds_spectrum(out["desorbed"], beta, np.arange(300.0, 1001.0, 12.0))
plt.figure(figsize=(6, 4))
plt.plot(centers, rate, "-o", ms=3)
plt.xlabel("Temperature (K)"); plt.ylabel("Desorption rate (H/s)")
plt.title("P2d: OKMC isochronal-ramp TDS")
plt.tight_layout(); plt.savefig("artifacts/p2d_okmc_tds.png", dpi=130)
print(f"desorbed={len(out['desorbed'])}  peak_T={centers[int(np.argmax(rate))]:.0f} K")
