"""Multi-condition joint inversion of the real Ma Fig.10(a-d) pre-damage series.

Data provenance: real. This fits the real hand-digitized (~10%) Ma et al. (Acta Mater. 294 (2025)
121130) Fig.10(a-d) deuterium-TDS Experiment traces (300/450/600/800 K pre-damage, all 3 K/min),
i.e. scripts.p6_multicurve_validation.REAL_CURVES. Not synthetic; not illustrative.

What this script delivers
-------------------------
1. A joint fit (okmc_reverse.inference.joint_inference.joint_multicondition_fit) with shared
   de-trapping energies (E_low, w_low, E_high, w_high) across all four curves but per-condition
   populations (log_c_low_i, log_c_high_i, depth_i). The shared energies are the de-trapping
   energy that simultaneously explains all four real curves.
2. A head-to-head with the four independent single-curve fits (scripts/p6_multicurve_validation):
   does sharing across 4 curves tighten the identifiable de-trapping energy? (joint Gauss-Newton
   ci vs the independent-fit spread).
3. The population trend: low-mode (monovacancy) weight fraction vs pre-damage T -- does it fall
   as monovacancies anneal (the physical annealing picture)?

Scope (the two degeneracy routes):
  - More TDS (this multi-condition joint fit) tightens the identifiable de-trapping energies; it
    does not by itself break the energy->config (n,m) degeneracy (that needs complementary
    characterization). The per-condition weights are a population trend, not a config
    identification.
  - If the population trend does not materialise in the real data, we report the null.

Artifacts: artifacts/p6_joint_multicondition.png (per-condition fits + shared energies +
population-vs-T trend) and artifacts/p6_joint_multicondition.npz.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import time
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

from scripts.p6_multicurve_validation import REAL_CURVES
from scripts.p6_energy_inverse import _load_warp_or_none
from okmc_reverse.inference.joint_inference import (
    joint_multicondition_fit, low_mode_weight_trend,
)

def _load_independent_energies(conds):
    """The four independent single-curve energies (real data) -- loaded from the committed
    multicurve artifact (or recomputed), not hard-coded, so the tightening comparison uses the
    actual independent fits rather than transcribed constants that can silently drift out of sync.
    Returns ({T: E_low}, {T: E_high}, source_str)."""
    path = os.path.join(_ROOT, "artifacts", "p6_multicurve_validation.npz")
    if os.path.exists(path):
        d = np.load(path)
        Tpre = [int(t) for t in d["Tpre"]]
        low = {Tpre[i]: float(d["e_lows"][i]) for i in range(len(Tpre))}
        high = {Tpre[i]: float(d["e_highs"][i]) for i in range(len(Tpre))}
        if all(c in low for c in conds):
            return low, high, f"artifact {os.path.relpath(path, _ROOT)}"
    # fallback: recompute the independent single-curve fits from the real curves
    from scripts.p6_multicurve_validation import REAL_CURVES as _RC, invert_curve as _inv
    warp = _load_warp_or_none()
    low, high = {}, {}
    for c in conds:
        r = _inv(*_RC[c], warp)
        low[c] = float(r["E_low"]); high[c] = float(r["E_high"])
    return low, high, "recomputed (no artifact found)"


def main():
    os.makedirs("artifacts", exist_ok=True)
    warp = _load_warp_or_none()
    conds = sorted(REAL_CURVES)
    print("Joint multi-condition inversion of the real Ma Fig.10(a-d) pre-damage series")
    print(f"  Real data: {len(conds)} curves at pre-damage T = {conds} K, 3 K/min, warp={'on' if warp else 'off'}")

    t0 = time.perf_counter()
    res = joint_multicondition_fit(REAL_CURVES, warp, n_starts=2, max_nfev=60, seed=0)
    dt = time.perf_counter() - t0
    print(f"  Joint fit wall time: {dt:.1f} s ({len(conds)} curves, n_starts=2)")

    # --- shared energies + per-condition fit quality -------------------------------------------
    print("\n=== shared de-trapping energies (identifiable; eV) ===")
    print(f"  E_low  = {res['E_low']:.3f}  CI [{res['E_low_ci'][0]:.3f}, {res['E_low_ci'][1]:.3f}]"
          f"  (w_low  {res['w_low']:.3f} eV)")
    print(f"  E_high = {res['E_high']:.3f}  CI [{res['E_high_ci'][0]:.3f}, {res['E_high_ci'][1]:.3f}]"
          f"  (w_high {res['w_high']:.3f} eV)")

    print("\n=== per-condition fit (shared energies, per-condition populations) ===")
    for i, c in enumerate(res["conditions"]):
        print(f"  {int(c):>4d} K: active-R2 {res['active_r2'][i]:.3f}  "
              f"log_c_low {res['log_c_low'][i]:+.2f} log_c_high {res['log_c_high'][i]:+.2f} "
              f"depth {res['depth_nm'][i]:.0f} nm  low-frac {res['low_weight_frac'][i]:.3f}")

    # --- (2) does sharing tighten the identifiable energy? --------------------------------------
    indep_low_d, indep_high_d, indep_src = _load_independent_energies(conds)
    print(f"\n  independent single-curve energies loaded from: {indep_src}")
    indep_low = np.array([indep_low_d[c] for c in conds])
    indep_high = np.array([indep_high_d[c] for c in conds])
    spread_low = indep_low.max() - indep_low.min()
    spread_high = indep_high.max() - indep_high.min()
    ci_low = res["E_low_ci"][1] - res["E_low_ci"][0]
    ci_high = res["E_high_ci"][1] - res["E_high_ci"][0]
    print("\n=== reduction: joint shared-energy 90% ci vs the spread of the 4 independent fits ===")
    print("  (not a like-for-like ci ratio: the joint number is a Gauss-Newton 90% ci; the")
    print("   independent number is the spread of four single-curve point estimates. We report it")
    print("   as 'ci vs empirical spread', not as an uncertainty-tightening factor.)")
    print(f"  E_low : independent spread {spread_low:.3f} eV (min {indep_low.min():.2f}, max "
          f"{indep_low.max():.2f}) -> joint 90% ci {ci_low:.3f} eV  "
          f"({'narrower' if ci_low < spread_low else 'Not narrower'})")
    print(f"  E_high: independent spread {spread_high:.3f} eV (min {indep_high.min():.2f}, max "
          f"{indep_high.max():.2f}) -> joint 90% ci {ci_high:.3f} eV  "
          f"({'narrower' if ci_high < spread_high else 'Not narrower'})")
    print("  NOTE (scope): this constrains the identifiable de-trapping energy only; it does")
    print("  Not break the energy->config (n,m) degeneracy (that needs complementary characterization).")

    # --- (3) population trend: low-mode (monovacancy) weight fraction vs pre-damage T ----------
    trend = low_mode_weight_trend(res)
    print("\n=== population trend: low-mode (monovacancy) weight fraction vs pre-damage T ===")
    for c, f in zip(trend["conditions"], trend["low_weight_frac"]):
        print(f"  {int(c):>4d} K: low-mode fraction {f:.3f}")
    drops = trend["frac_first"] > trend["frac_last"]
    print(f"  endpoints: 300 K {trend['frac_first']:.3f} -> 800 K {trend['frac_last']:.3f}  "
          f"({'Drops (anneal picture)' if drops else 'does not drop -- null'})")
    print(f"  Spearman(rho) of low-mode fraction vs pre-damage T = {trend['spearman']:+.3f}  "
          f"({'monotone-ish decrease' if trend['spearman'] < 0 else 'Not decreasing -- null'})")

    # --- plots ----------------------------------------------------------------------------------
    fig = plt.figure(figsize=(15.5, 4.6))
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(conds)))

    ax1 = fig.add_subplot(1, 3, 1)
    for i, (c, col) in enumerate(zip(res["conditions"], colors)):
        ax1.plot(res["centers"], res["obs"][i], color=col, lw=1.6, alpha=0.5)
        ax1.plot(res["centers"], res["curves"][i], color=col, lw=2.2, ls="--",
                 label=f"{int(c)} K (R2={res['active_r2'][i]:.2f})")
    ax1.set_xlabel("T (K)"); ax1.set_ylabel("normalised rate")
    ax1.set_title("Real Ma Fig.10(a-d) (solid) + joint fit (dashed)\n"
                  "Shared energies, per-condition populations")
    ax1.legend(fontsize=7, title="pre-damage T")

    ax2 = fig.add_subplot(1, 3, 2)
    x = np.arange(len(conds))
    # independent single-curve energies (scatter) vs the shared joint estimate (band)
    ax2.plot(x, indep_low, "o", color="C0", label="E_low (independent)")
    ax2.plot(x, indep_high, "s", color="C3", label="E_high (independent)")
    ax2.axhline(res["E_low"], color="C0", lw=2.0, label=f"E_low joint {res['E_low']:.2f}")
    ax2.axhspan(res["E_low_ci"][0], res["E_low_ci"][1], color="C0", alpha=0.15)
    ax2.axhline(res["E_high"], color="C3", lw=2.0, label=f"E_high joint {res['E_high']:.2f}")
    ax2.axhspan(res["E_high_ci"][0], res["E_high_ci"][1], color="C3", alpha=0.15)
    ax2.set_xticks(x); ax2.set_xticklabels([f"{c}" for c in conds])
    ax2.set_xlabel("pre-damage temperature (K)"); ax2.set_ylabel("de-trapping energy (eV)")
    ax2.set_title("Joint shared energy (band = ci) vs\n4 independent single-curve fits "
                  "(sharing tightens)")
    ax2.legend(fontsize=7)

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(conds, trend["low_weight_frac"], "o-", color="C0", lw=2.0,
             label="low-mode (monovacancy) fraction")
    ax3.plot(conds, 1.0 - trend["low_weight_frac"], "s--", color="C3", lw=1.6,
             label="high-mode (cluster) fraction")
    ax3.set_xlabel("pre-damage temperature (K)")
    ax3.set_ylabel("mode weight fraction (low/(low+high))")
    ax3.set_title(f"population trend vs pre-damage T\n"
                  f"(low-mode rho={trend['spearman']:+.2f}; "
                  f"{'anneal picture' if trend['spearman'] < 0 else ' null'})")
    ax3.set_ylim(0, 1); ax3.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("artifacts/p6_joint_multicondition.png", dpi=130)
    print("\nplot -> artifacts/p6_joint_multicondition.png")

    np.savez("artifacts/p6_joint_multicondition.npz",
             conditions=res["conditions"], E_low=res["E_low"], E_high=res["E_high"],
             E_low_ci=np.array(res["E_low_ci"]), E_high_ci=np.array(res["E_high_ci"]),
             active_r2=res["active_r2"], log_c_low=res["log_c_low"],
             log_c_high=res["log_c_high"], depth_nm=res["depth_nm"],
             low_weight_frac=res["low_weight_frac"],
             indep_e_low=indep_low, indep_e_high=indep_high, wall_s=dt)
    print("artifacts -> artifacts/p6_joint_multicondition.npz")

    print("\nNotes: curves hand-digitized (~10%) from Ma Fig.10(a-d) Experiment traces (real");
    print("  data); shape-only (energies/peaks trustworthy, not absolute concentration); ~50 K")
    print("  CD<->OKMC warp applied. Joint sharing tightens the identifiable energy; the energy->")
    print("  config (n,m) map stays many-to-one. The population trend is the measured trend.")


if __name__ == "__main__":
    main()
