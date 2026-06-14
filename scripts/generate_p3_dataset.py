"""Generate the P3 prototype (theta, TDS) dataset; print timing + a sample plot.

Performance notes:
- cd_tds bins traps by de-trapping energy (<=24) so the stiff CD solve is uniform ~1-8 s/run.
- BLAS thread pinning (set before numpy import) is required: without it, N_JOBS worker
  processes each spawn multi-threaded BLAS and oversubscribe the cores, so wall time
  *increases*. Pinned to 1 thread/process, the process pool gives the real speed-up.
- The work is under `if __name__ == "__main__"` (macOS 'spawn' re-imports this module).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")        # pin BLAS to 1 thread/process (before numpy import)

import argparse
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from okmc_reverse.data.generate import generate_dataset, save_dataset
from okmc_reverse.calibration import load_warp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warp", action="store_true",
                    help="route generation through the CD<->OKMC temperature-calibrated forward")
    args = ap.parse_args()

    N = 1000
    cd_n_points = 12                             # reduced CD grid (peak T stable vs npts=40 to ~2%)
    n_jobs = max(1, min(8, (os.cpu_count() or 2) - 1))
    edges = np.arange(300.0, 1001.0, 12.0)
    os.makedirs("data", exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)

    warp = load_warp() if args.warp else None
    if warp is not None:
        print(f"using calibrated forward: warp={ {k: warp[k] for k in ('kind','dT') if k in warp} }")

    t0 = time.time()
    Theta, X, centers = generate_dataset(N, edges, np.random.default_rng(0), beta=3.0 / 60.0,
                                         cd_n_points=cd_n_points, n_jobs=n_jobs, warp=warp)
    dt = time.time() - t0
    save_dataset("data/p3_prototype.npz", Theta, X, centers)
    nontrivial = int((X.max(axis=1) > 0).sum())
    tag = "CALIBRATED" if warp is not None else "raw"
    print(f"[{tag}] generated {N} on {n_jobs} procs in {dt:.0f}s ({dt / N * 1000:.0f} ms/run "
          f"effective); nontrivial={nontrivial}/{N}; Theta{Theta.shape} X{X.shape}; "
          f"cd_n_points={cd_n_points}")

    plt.figure(figsize=(6, 4))
    for i in range(8):
        plt.plot(centers, X[i], alpha=0.7)
    plt.xlabel("Temperature (K)")
    plt.ylabel("Desorption rate (noisy)")
    plt.title("P3 prototype: sample CD TDS curves")
    plt.tight_layout()
    plt.savefig("artifacts/p3_sample_curves.png", dpi=130)


if __name__ == "__main__":
    main()
