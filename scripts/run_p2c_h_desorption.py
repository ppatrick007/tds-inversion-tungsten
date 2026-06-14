"""Isothermal H de-trapping/desorption from a small cluster population (FPKMC mobile H)."""
import sys
from pathlib import Path

# Make the package importable when run directly as `python scripts/run_p2c_h_desorption.py`
# (direct invocation puts scripts/ on sys.path instead of the project root).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from okmc_reverse.okmc.box import Box
from okmc_reverse.okmc.cluster import VacancyCluster
from okmc_reverse.okmc.kmc import run_isothermal

rng = np.random.default_rng(0)
box = Box(15.0, 15.0, 15.0)
clusters = []
for _ in range(30):
    c = VacancyCluster(rng.uniform(0, 15), rng.uniform(0, 15), rng.uniform(0, 15), 3)
    c.m = 3
    clusters.append(c)
h0 = sum(c.m for c in clusters)
out = run_isothermal(clusters, box, T=900.0, max_hops=2_000_000, rng=rng,
                     top_absorbing=True, enable_H=True)
trapped = sum(c.m for c in out["clusters"])
print(f"H0={h0}  desorbed={len(out['desorbed'])}  trapped_left={trapped}  "
      f"conserved={trapped + len(out['desorbed']) == h0}")
