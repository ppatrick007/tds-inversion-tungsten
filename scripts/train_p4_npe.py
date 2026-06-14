"""Train the P4 amortized NPE on the P3 (theta, TDS) dataset, then report and demo it.

What it does:
- train_npe on the first 800 samples (max_epochs=60; chosen in the timing pass —
  N=800/60ep trains in ~6 s, far under the 5-min budget, and gives clean identifiability).
- save the trained posterior to models/p4_npe.pt (gitignored).
- pick one held-out test curve, draw posterior marginals for all 6 theta (truth as a vline),
  and write the figure to artifacts/p4_posterior.png.
- print the per-theta posterior-std identifiability table (theta normalised to [0,1]:
  log10_vac_frac tight / size_sigma wide) and the SBC frac_extreme.

BLAS is pinned to 1 thread before numpy import (matching conftest/dataset-gen): the work here
is many small tensor ops where multi-threaded BLAS is pure overhead.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")        # pin BLAS to 1 thread (before numpy import)

import time
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from okmc_reverse.data.generate import load_dataset
from okmc_reverse.inference.npe import train_npe, posterior_samples, preprocess_x
from okmc_reverse.config.parameterization import THETA_NAMES, THETA_BOUNDS

MAX_EPOCHS = 60        # from the timing pass: ~6 s at N=800, well under the 5-min budget
N_TRAIN = 800
DATA = "data/p3_prototype.npz"


def main():
    Th, X, _ = load_dataset(DATA)
    lo = np.array([THETA_BOUNDS[n][0] for n in THETA_NAMES])
    hi = np.array([THETA_BOUNDS[n][1] for n in THETA_NAMES])

    t0 = time.time()
    post, info = train_npe(Th[:N_TRAIN], X[:N_TRAIN], max_epochs=MAX_EPOCHS, seed=0)
    dt = time.time() - t0
    print(f"trained NPE on {N_TRAIN} samples, max_epochs={MAX_EPOCHS} in {dt:.0f}s")

    os.makedirs("models", exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)
    with open("models/p4_npe.pt", "wb") as f:
        pickle.dump(post, f)
    print("saved posterior -> models/p4_npe.pt")

    # --- identifiability table: per-theta mean posterior std over 30 held-out curves --------
    test = slice(N_TRAIN, N_TRAIN + 30)
    stds = []
    for x in X[test]:
        s = (posterior_samples(post, x, n=300) - lo) / (hi - lo)
        stds.append(s.std(0))
    stds = np.mean(stds, 0)
    print("\nper-theta posterior std (theta normalised to [0,1]; prior std ~0.29):")
    order = np.argsort(stds)
    for i in order:
        tag = "  <- identifiable" if stds[i] < 0.20 else ("  <- ~degenerate" if stds[i] > 0.26 else "")
        print(f"  {THETA_NAMES[i]:16s} std={stds[i]:.3f}{tag}")

    # --- SBC frac_extreme ------------------------------------------------------------------
    from sbi.diagnostics import run_sbc
    thetas = torch.as_tensor(Th[N_TRAIN:N_TRAIN + 70], dtype=torch.float32)
    xs = preprocess_x(X[N_TRAIN:N_TRAIN + 70])
    ranks, _ = run_sbc(thetas, xs, post, num_posterior_samples=200, show_progress_bar=False)
    ranks = np.asarray(ranks)
    frac_extreme = float(((ranks < 5) | (ranks > 195)).mean())
    print(f"\nSBC frac_extreme = {frac_extreme:.4f}  (catastrophic if >0.6)")

    # --- posterior-marginals demo on one test curve ----------------------------------------
    idx = N_TRAIN
    truth = Th[idx]
    samples = posterior_samples(post, X[idx], n=2000)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for k, ax in enumerate(axes.ravel()):
        ax.hist(samples[:, k], bins=40, range=THETA_BOUNDS[THETA_NAMES[k]],
                color="steelblue", alpha=0.75, density=True)
        ax.axvline(truth[k], color="crimson", lw=2, label="truth")
        ax.set_title(f"{THETA_NAMES[k]}  (std={(samples[:, k].std()/(hi[k]-lo[k])):.2f})")
        ax.set_yticks([])
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"P4 NPE posterior marginals on held-out curve #{idx}")
    fig.tight_layout()
    fig.savefig("artifacts/p4_posterior.png", dpi=130)
    print("\nsaved posterior marginals -> artifacts/p4_posterior.png")


if __name__ == "__main__":
    main()
