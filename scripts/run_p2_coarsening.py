"""Anneal an ensemble of mono-vacancies and print the cluster-size distribution."""
import sys
from pathlib import Path

# Make the package importable when run directly as `python scripts/run_p2_coarsening.py`
# (direct invocation puts scripts/ on sys.path instead of the project root).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from collections import Counter
from okmc_reverse.okmc.box import Box
from okmc_reverse.okmc.cluster import VacancyCluster
from okmc_reverse.okmc.kmc import run_isothermal

rng = np.random.default_rng(0)
box = Box(20.0, 20.0, 20.0)
clusters = [VacancyCluster(rng.uniform(0, 20), rng.uniform(0, 20), rng.uniform(0, 20), 1) for _ in range(300)]
out = run_isothermal(clusters, box, T=1100.0, max_hops=80000, rng=rng, top_absorbing=False)
sizes = Counter(c.n for c in out["clusters"])
print("mean size:", np.mean([c.n for c in out["clusters"]]), "size hist:", dict(sorted(sizes.items())))
