"""Overlay CD (mean-field) and OKMC (spatial) TDS for the same configuration; print the gap."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from okmc_reverse.config.configuration import ClusterSpec, Configuration
from okmc_reverse.compare import compare_tds

# A denser config so spatial re-trapping (which CD's mean field underestimates) shows up.
cfg = Configuration([ClusterSpec(4, count=300, m=1), ClusterSpec(10, count=200, m=1)],
                    depth_nm=150.0, area_nm2=120.0 * 120.0)
res = compare_tds(cfg, beta=3.0 / 60.0, n_T_steps=80, okmc_seed=0)
T_ok, r_ok = res["okmc"]
T_cd, r_cd = res["cd"]
plt.figure(figsize=(6, 4))
plt.plot(T_cd, r_cd / max(r_cd.max(), 1e-30), label="CD (mean-field)")
plt.plot(T_ok, r_ok / max(r_ok.max(), 1e-30), "-o", ms=3, label="OKMC (spatial)")
plt.xlabel("Temperature (K)")
plt.ylabel("Normalised desorption rate")
plt.legend()
plt.title("P2e: CD vs OKMC TDS (same configuration)")
plt.tight_layout()
plt.savefig("artifacts/p2e_cd_vs_okmc.png", dpi=130)
print(f"peak_okmc={res['peak_okmc']:.0f} K  peak_cd={res['peak_cd']:.0f} K  "
      f"wasserstein={res['wasserstein']:.2f}  n_retrap={res['n_retrap']}")
