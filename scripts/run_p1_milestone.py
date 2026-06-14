# scripts/run_p1_milestone.py
"""Run the P1 milestone and save a TDS plot to artifacts/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from okmc_reverse.forward.cd import Grid, solve_stage, tds_from_results
from okmc_reverse.forward.examples import reference_like_traps, reference_ramp

grid = Grid(length_um=1.5, n_points=41)
traps = reference_like_traps()
res = solve_stage(traps, grid, reference_ramp(), y0=None,
                  c_trap_init=[t.density_um3 for t in traps], c_mobile_init=0.0, n_out=800)
T, rate = tds_from_results([res])
plt.figure(figsize=(6, 4))
plt.plot(T, rate)
plt.xlabel("Temperature (K)"); plt.ylabel("Desorption rate (arb.)")
plt.title("P1 milestone: cluster-dynamics TDS (bimodal)")
plt.tight_layout(); plt.savefig("artifacts/p1_milestone_tds.png", dpi=130)
print("peaks saved to artifacts/p1_milestone_tds.png")
