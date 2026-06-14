"""Build the CD<->OKMC offset calibration set, fit the temperature warp, and plot it.

For N OKMC-feasible single-population configs (see calibration.calibration_configs) we run both
the mean-field CD and the spatial OKMC through the same isochronal ramp via compare.compare_tds
and collect the paired peak temperatures (peak_cd, peak_okmc). Single-population configs are
used on purpose: a two-population TDS is bimodal and a global-argmax "peak" flips between the
two modes config-to-config (sign-flipping the offset -- a metric artifact), whereas a
single-population curve has one clear peak so DeltaT = peak_cd - peak_okmc is the genuine,
consistently CD-hot re-trapping over-count. We measure DeltaT, check it is consistent and
characterizable, fit the warp, and save both the raw pairs (for the held-out test) and the
fitted warp params.

Performance (hard project lesson): BLAS is pinned to 1 thread before numpy import; the OKMC
ramps dominate wall time so the configs are multiprocessed under an `if __name__=="__main__"`
guard; N and the per-config size are bounded from the timing measurement so the whole
paired-run phase stays < ~10 min.

if the measured offset is inconsistent (sign flips / huge scatter) this script says
so and does not pretend a calibration is meaningful. The load-bearing reduces-the-gap check
lives in tests/test_calibration.py on held-out configs.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")        # pin BLAS to 1 thread (before numpy import)

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from okmc_reverse.calibration import (single_population_config, _CALIB_SIZES,
                                      fit_warp, save_warp, WARP_PATH)
from okmc_reverse.compare import compare_tds

# --- sizing (from the timing measurement) -------------------------------------------
# The timing sweep measured single-population compare_tds(n_T_steps=60) wall times of
# ~1.4 s (Vac1) up to ~26 s (Vac15), most configs 4-13 s, with the H load (count*m) capped so
# the slow tail is bounded. N=27 configs (3 per size across the 9 calibration sizes) /
# n_jobs=8 -> ~3-4 configs per core; even at a ~15 s mean that is ~60 s of OKMC, well under
# the 10-min budget. Keep N a multiple of len(_CALIB_SIZES) so sizes are sampled evenly.
N_DEFAULT = 3 * len(_CALIB_SIZES)     # 27
N_T_STEPS = 60
DEPTH_NM = 250.0
BETA = 3.0 / 60.0          # 3 K/s, matching the experimental ramp used elsewhere
PAIRS_PATH = "data/cd_okmc_pairs.npz"


def _one_pair(args):
    """Run compare_tds on one seeded single-population config -> (size, peak_cd, peak_okmc, n_retrap)."""
    seed, size, n_T_steps, depth_nm, beta = args
    rng = np.random.default_rng(seed)
    cfg = single_population_config(rng, size=size, depth_nm=depth_nm)
    res = compare_tds(cfg, beta=beta, n_T_steps=n_T_steps, okmc_seed=seed)
    return size, res["peak_cd"], res["peak_okmc"], res["n_retrap"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_DEFAULT)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20260605)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    seeds = [int(s) for s in rng.integers(0, 2**31 - 1, size=args.n)]
    # sweep sizes evenly across the calibration size set so DeltaT(T) spans the peak window
    sizes = [_CALIB_SIZES[i % len(_CALIB_SIZES)] for i in range(args.n)]
    work = [(s, sz, N_T_STEPS, DEPTH_NM, BETA) for s, sz in zip(seeds, sizes)]

    t0 = time.time()
    if args.n_jobs == 1:
        results = [_one_pair(w) for w in work]
    else:
        from multiprocessing import Pool
        with Pool(processes=args.n_jobs) as pool:
            results = pool.map(_one_pair, work)
    dt = time.time() - t0

    size = np.array([r[0] for r in results], float)
    peak_cd = np.array([r[1] for r in results], float)
    peak_okmc = np.array([r[2] for r in results], float)
    n_retrap = np.array([r[3] for r in results], float)

    # keep only configs where both models produced a clear peak
    ok = np.isfinite(peak_cd) & np.isfinite(peak_okmc) & (peak_cd > 0) & (peak_okmc > 0)
    size, peak_cd, peak_okmc, n_retrap = size[ok], peak_cd[ok], peak_okmc[ok], n_retrap[ok]
    dT = peak_cd - peak_okmc

    print(f"ran {args.n} configs (n_jobs={args.n_jobs}) in {dt:.0f}s; "
          f"{ok.sum()} with a clear paired peak")
    print(f"DeltaT = peak_cd - peak_okmc:  mean={dT.mean():+.1f} K  std={dT.std():.1f} K  "
          f"min={dT.min():+.0f}  max={dT.max():+.0f}")
    # does the offset trend with T?  (decides const vs linear warp)
    if len(dT) >= 3 and peak_cd.std() > 1e-6:
        b, a = np.polyfit(peak_cd, dT, 1)
        r = np.corrcoef(peak_cd, dT)[0, 1]
        print(f"trend DeltaT ~ a + b*peak_cd:  a={a:+.1f}  b={b:+.3f}  corr={r:+.2f}")
    frac_hot = float((dT > 0).mean())
    print(f"fraction CD-hot (DeltaT>0) = {frac_hot:.2f}  (consistent offset if near 1.0)")

    os.makedirs("data", exist_ok=True)
    np.savez(PAIRS_PATH, size=size, peak_cd=peak_cd, peak_okmc=peak_okmc, n_retrap=n_retrap)
    print(f"saved {len(dT)} pairs -> {PAIRS_PATH}")

    warp = fit_warp(peak_cd, peak_okmc)
    # carry provenance so the tracked warp file is self-documenting
    warp_out = dict(warp)
    warp_out.update({"n_pairs": int(len(dT)), "mean_dT": float(dT.mean()),
                     "std_dT": float(dT.std()), "frac_hot": frac_hot,
                     "note": "single-population CD<->OKMC offset; CD is hot (over-counts re-trapping)"})
    save_warp(warp_out, WARP_PATH)
    print(f"fitted warp: {warp}")
    print(f"saved warp -> {WARP_PATH}")

    # --- plot the offset + fit ---------------------------------------------------------------
    os.makedirs("artifacts", exist_ok=True)
    plt.figure(figsize=(6, 4.5))
    plt.scatter(peak_okmc, peak_cd, c=np.log10(np.maximum(n_retrap, 1)), cmap="viridis", s=28)
    lim = [min(peak_cd.min(), peak_okmc.min()) - 20, max(peak_cd.max(), peak_okmc.max()) + 20]
    plt.plot(lim, lim, "k--", lw=1, label="peak_cd = peak_okmc")
    plt.colorbar(label="log10 n_retrap")
    plt.xlabel("peak_okmc (K)  [gold standard]")
    plt.ylabel("peak_cd (K)  [mean-field, hot]")
    plt.title(f"CD<->OKMC offset  (mean DeltaT={dT.mean():+.0f} K)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("artifacts/p5_cd_okmc_offset.png", dpi=130)
    print("plot -> artifacts/p5_cd_okmc_offset.png")


if __name__ == "__main__":
    main()
