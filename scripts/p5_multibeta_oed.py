"""P5 multi-condition (multi-beta) OED: single-beta vs multi-beta inversion, payoff.

Generates a shared multi-beta dataset (each theta -> a stack of K TDS curves, one per heating
rate beta), trains two NPEs on the same configs with the same architecture differing only in
the channel count -- single-beta on the middle (3 K/min) curve (the existing single-curve
setup) and multi-beta on the full K-curve stack -- and compares the per-theta posterior width
on held-out configs. This is the OED comparison: does inverting a beta-family tighten the
theta directions a single curve under-determines (`fill_small`, `size_small`, the low-T mode)?

Result (do not oversell): on this parameterization the multi-beta payoff is null/weak.
The continuous (size_small, fill_small) map through `theta_to_config` to a discrete (n, m)
vacancy/H cell; within a cell the noiseless TDS curve is identical at every beta, so neither
the within-cell continuous value nor any number of heating rates can recover it -- the
posterior std on these directions is pinned at an irreducible within-cell floor that
multi-beta cannot lower. Multi-beta only helps resolve which cell (the discrete part), which a
single curve's peak position already largely fixes. So multi-beta does not tighten
fill_small/size_small by any appreciable margin; measured reductions are ~1-3% (within
seed noise of zero). The Kissinger physics is real (peak T shifts ~20-40 K from 1->10 K/min),
but the quantized parameterization masks it. The demo prints the
true per-theta (std_single, std_multi, % reduction) table and saves the marginal-overlay plot.

Synthetic OED demonstration on configs with known truth. A real multi-beta application needs a
measured beta-family for one sample (not available; the ref's Fig.10 panels vary pre-damage T,
not beta). State this. Heating rates beta in {1, 3, 10} K/min span a decade (Kissinger needs a
beta range; the 1 K/min ramp is ~3x slower to solve, still cheap).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")        # pin BLAS to 1 thread/process (before numpy import)

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from okmc_reverse.config.parameterization import THETA_NAMES, THETA_BOUNDS
from okmc_reverse.data.generate import generate_multibeta_dataset
from okmc_reverse.inference.npe import posterior_samples, train_npe

BETAS = [1.0 / 60.0, 3.0 / 60.0, 10.0 / 60.0]   # 1, 3, 10 K/min (single-beta = the middle one)
MIDDLE = 1                                       # index of the 3 K/min curve in the stack
DATA_PATH = "data/p5_multibeta.npz"
UNDERDETERMINED = ("fill_small", "size_small")   # the low-T directions a single curve can't fix


def build_or_load_dataset(n=830, seed=0, cd_n_points=12, regenerate=False):
    """Return (Theta, X[n,K,58], centers) -- the shared multi-beta dataset.

    Reproducible for a given seed/grid; cached at DATA_PATH (gitignored, like data/p3_*.npz).
    """
    edges = np.arange(300.0, 1001.0, 12.0)
    if (not regenerate) and os.path.exists(DATA_PATH):
        d = np.load(DATA_PATH)
        return d["Theta"], d["X"], d["centers"]
    n_jobs = max(1, min(8, (os.cpu_count() or 2) - 1))
    t0 = time.time()
    Theta, X, centers = generate_multibeta_dataset(
        n, edges, np.random.default_rng(seed), betas=BETAS,
        cd_n_points=cd_n_points, n_jobs=n_jobs)
    os.makedirs("data", exist_ok=True)
    np.savez(DATA_PATH, Theta=Theta, X=X, centers=centers)
    print(f"generated {n} multi-beta configs on {n_jobs} procs in {time.time()-t0:.0f}s; "
          f"Theta{Theta.shape} X{X.shape}")
    return Theta, X, centers


def _norm01(theta_vals):
    lo = np.array([THETA_BOUNDS[n][0] for n in THETA_NAMES])
    hi = np.array([THETA_BOUNDS[n][1] for n in THETA_NAMES])
    return (np.asarray(theta_vals) - lo) / (hi - lo)


def per_theta_std(posterior, get_x, n_test, n_samples=300):
    """Mean (over held-out configs) per-theta posterior std, theta normalised to [0, 1]."""
    acc = []
    for i in range(n_test):
        s = _norm01(posterior_samples(posterior, get_x(i), n=n_samples))
        acc.append(s.std(0))
    return np.mean(acc, 0)


def run_oed_comparison(Theta, X, *, n_train=700, n_test=30, max_epochs=80, seed=0):
    """Fair, leakage-free single-vs-multi comparison on the same train/test split.

    single-beta: train on X[:, MIDDLE, :] (the 3 K/min curve), condition on that curve.
    multi-beta : train on the full X[:, :, :] stack,         condition on the full stack.
    Returns (std_single, std_multi) -- per-theta mean posterior std (theta in [0, 1]).
    """
    Th_tr, X_tr = Theta[:n_train], X[:n_train]
    X_te = X[n_train:n_train + n_test]
    post_s, _ = train_npe(Th_tr, X_tr[:, MIDDLE, :], max_epochs=max_epochs, seed=seed)
    post_m, _ = train_npe(Th_tr, X_tr, max_epochs=max_epochs, seed=seed)
    std_s = per_theta_std(post_s, lambda i: X_te[i, MIDDLE, :], n_test)
    std_m = per_theta_std(post_m, lambda i: X_te[i], n_test)
    return post_s, post_m, std_s, std_m


def print_table(std_single, std_multi):
    """Per-theta (std_single, std_multi, % reduction) table + overall. Returns the dict."""
    ds, dm = dict(zip(THETA_NAMES, std_single)), dict(zip(THETA_NAMES, std_multi))
    print(f"\n{'theta':14s}{'std_single':>11s}{'std_multi':>11s}{'%reduction':>12s}")
    for nm in THETA_NAMES:
        red = 100.0 * (ds[nm] - dm[nm]) / ds[nm]
        flag = "  <- under-determined" if nm in UNDERDETERMINED else ""
        print(f"{nm:14s}{ds[nm]:11.4f}{dm[nm]:11.4f}{red:11.1f}%{flag}")
    o_s, o_m = float(np.mean(std_single)), float(np.mean(std_multi))
    print(f"{'OVERALL':14s}{o_s:11.4f}{o_m:11.4f}{100*(o_s-o_m)/o_s:11.1f}%")
    reductions = {nm: 100.0 * (ds[nm] - dm[nm]) / ds[nm] for nm in THETA_NAMES}
    best = max(reductions, key=reductions.get)
    print(f"\nMost-tightened theta: {best} ({reductions[best]:+.1f}%)")
    print(f"Overall posterior-width reduction (mean per-theta std): {100*(o_s-o_m)/o_s:+.1f}%")
    print("OED verdict:")
    for nm in UNDERDETERMINED:
        verdict = ("Tightened >=10%" if dm[nm] <= 0.9 * ds[nm]
                   else f"Not tightened by a real margin (ratio {dm[nm]/ds[nm]:.3f})")
        print(f"  {nm:12s}: {verdict}")
    print("  => Multi-beta does not deliver the hoped OED payoff on this parameterization;")
    print("     the quantized (n, m) cell pins fill_small/size_small at a within-cell floor")
    print("     no number of heating rates can lower.")
    return reductions


def plot_marginals(post_s, post_m, Theta, X, n_train, centers, out_path):
    """Overlay single (one color) vs multi (another) per-theta marginals for one held-out config."""
    ci = n_train          # first held-out config
    truth = Theta[ci]
    x_single = X[ci, MIDDLE, :]
    x_multi = X[ci]
    s_single = posterior_samples(post_s, x_single, n=2000)
    s_multi = posterior_samples(post_m, x_multi, n=2000)

    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    axes = axes.ravel()
    for j, nm in enumerate(THETA_NAMES):
        ax = axes[j]
        lo, hi = THETA_BOUNDS[nm]
        bins = np.linspace(lo, hi, 30)
        ax.hist(s_single[:, j], bins=bins, density=True, alpha=0.5,
                color="tab:blue", label="single-beta (3 K/min)")
        ax.hist(s_multi[:, j], bins=bins, density=True, alpha=0.5,
                color="tab:orange", label="multi-beta (1,3,10 K/min)")
        ax.axvline(truth[j], color="k", ls="--", lw=1.5, label="truth")
        ax.set_title(nm + (" *" if nm in UNDERDETERMINED else ""))
    # last panel: the K curves for this config
    ax = axes[-1]
    for k, b in enumerate(BETAS):
        ax.plot(centers, X[ci, k, :], label=f"{b*60:.0f} K/min", alpha=0.8)
    ax.set_xlabel("T (K)"); ax.set_ylabel("desorption rate")
    ax.set_title("beta-family curves (this config)")
    ax.legend(fontsize=7)
    axes[0].legend(fontsize=7)
    fig.suptitle("P5 OED: single-beta vs multi-beta posterior marginals (* = under-determined)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=130)
    print(f"saved {out_path}")


def main():
    Theta, X, centers = build_or_load_dataset()
    post_s, post_m, std_s, std_m = run_oed_comparison(Theta, X)
    print_table(std_s, std_m)
    plot_marginals(post_s, post_m, Theta, X, n_train=700, centers=centers,
                   out_path="artifacts/p5_multibeta_oed.png")


if __name__ == "__main__":
    main()
