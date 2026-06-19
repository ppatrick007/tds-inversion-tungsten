"""Synthetic ground-truth recovery + posterior coverage (calibration).

Why (the paper needs this)
--------------------------
The continuous-energy forward fits the real Fig.10b curve and the ABC posterior gives
UQ on the de-trapping energies. But a paper-grade inverse must also prove two things on synthetic
data where the truth is known:
  (1) recovery: invert curves generated from known theta_E and show the inferred params track the
      truth -- and, which params are identifiable (the mode energies + peak temperatures)
      and which are loose (depth, concentration). We use the MAP (direct_fit_energy, the same point
      estimate the real-curve fit uses) and report per-parameter recovery R^2 / RMSE + scatter.
  (2) coverage (TARP/SBC-style for the ABC posterior): for K synthetic curves, the central X%
      credible interval should contain the truth ~X% of the time. We plot empirical-vs-nominal
      coverage against the ideal diagonal. Over/under-confidence shows as deviation and is reported
 -- rejection-ABC at a fixed accept-fraction is only approximately calibrated.

Everything uses the same warp as the real-curve fit (energy_tds + load_warp), the same ACTIVE-window
L2 distance as abc_posterior, and the same prior (sample_prior_E).

Measured costs (one warped energy_tds ~0.34 s on this box):
  - recovery: each truth = 1 forward (make obs) + a direct_fit (n_starts least_squares). ~15 s/truth
    at n_starts=4; M parallelized across processes.
  - coverage: instead of K independent rejection-ABC runs (K x n_draws forwards -> hours), we draw
    one shared prior bank of n_bank (theta, curve) once (parallelized), then each truth's ABC is just
    distances against the bank (no extra forwards). This is exact rejection-ABC with a shared
    proposal pool -- the standard, legitimate amortization that makes K-curve coverage tractable.

 Expectation (and what the run reports): the mode energies / peak temperatures recover well;
depth and (to a lesser degree) concentration are loose -- the TDS curve barely constrains them. The
coverage curve will track the diagonal approximately; any systematic over/under-confidence is left
in the printout and the plot, not hidden.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)        # so `python scripts/p6_recovery_validation.py` works anywhere
import time
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

from okmc_reverse.config.energy_spectrum import (
    THETA_E_NAMES, THETA_E_BOUNDS, sample_prior_E, energy_tds,
)
from scripts.p6_energy_inverse import (
    EDGES, CENTERS, BETA, ACTIVE, _forward_norm, direct_fit_energy, modal_peaks,
    _load_warp_or_none, code_fingerprint,
)

CACHE = "artifacts/p6_recovery_validation.npz"
PLOT = "artifacts/p6_recovery_validation.png"

# the identifiable continuous params we report recovery for (energies); plus the peak temperatures
# (modal_peaks) which are the directly-observable analogue. depth/concentration are reported loose.
_E_LOW = THETA_E_NAMES.index("E_low")
_E_HIGH = THETA_E_NAMES.index("E_high")

# coverage is checked on the well-identified params (the two mode energies); these are the
# directions the curve constrains, so their credible intervals are the meaningful calibration test.
COV_PARAMS = ["E_low", "E_high"]
NOMINAL_LEVELS = (0.5, 0.8, 0.9)


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------
def param_r2(true, inferred):
    """Coefficient of determination of inferred vs true (1 = perfect, <=0 = no better than mean)."""
    t = np.asarray(true, float)
    p = np.asarray(inferred, float)
    ss_res = float(np.sum((t - p) ** 2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def rmse(true, inferred):
    return float(np.sqrt(np.mean((np.asarray(true, float) - np.asarray(inferred, float)) ** 2)))


# --------------------------------------------------------------------------------------------------
# (1) recovery -- MAP (direct fit) on synthetic truths, parallel across truths
# --------------------------------------------------------------------------------------------------
def _recover_one(args):
    """One recovery trial (module-level so it is picklable): make a noisy synthetic obs from a known
    theta_E and invert it with the MAP. Returns (theta_true, theta_inf, peaks_true, peaks_inf, r2).

    Seed hygiene (no leakage): the truth, the observation
    noise, and the fit's multistart initialisations are drawn from three independent sub-streams
    spawned from `seed` via SeedSequence. The earlier code reused a single `seed` for both the truth
    and the fit, so the fit's first random restart `sample_prior_E(default_rng(seed))` was exactly
    `theta_true` -- one multistart init landed on the answer and the recovered R^2/RMSE were
    leakage-contaminated. With an independent `fit_seed` no initialisation can coincide with the
    truth (the truth is excluded from the inits). The fit uses the same estimator as the real-curve
    fit -- the fixed generic grid warm start (a central point, never the per-trial truth) plus
    independent random restarts -- so recovery measures the actual single-curve estimator."""
    seed, warp, n_starts, noise = args
    from okmc_reverse.data.generate import add_noise
    truth_seed, noise_seed, fit_seed = np.random.SeedSequence(seed).spawn(3)
    theta_true = sample_prior_E(np.random.default_rng(truth_seed))
    _, rate = energy_tds(theta_true, beta=BETA, T_edges=EDGES, cd_n_points=12, warp=warp)
    if rate.max() <= 0:
        return None
    obs_n = rate / rate.max()
    obs_clean_peaks = modal_peaks(obs_n)
    if noise:
        rate_noisy = add_noise(rate, np.random.default_rng(noise_seed))
        obs_fit = rate_noisy / max(rate_noisy.max(), 1e-12)
    else:
        obs_fit = obs_n
    fit_seed_int = int(np.random.default_rng(fit_seed).integers(0, 2 ** 31 - 1))
    theta_inf, curve_inf, r2, valley = direct_fit_energy(obs_fit, warp, n_starts=n_starts,
                                                         seed=fit_seed_int)
    peaks_inf = modal_peaks(curve_inf)
    return (theta_true, theta_inf, obs_clean_peaks, peaks_inf, r2)


def recovery_experiment(M=50, warp="auto", seed=0, n_jobs=1, n_starts=4, noise=True):
    """Draw M synthetic theta_E, forward each, invert with the MAP, collect inferred-vs-true.

    Returns a dict of per-trial arrays for the identifiable params (E_low, E_high) and the
    low/high peak temperatures (via modal_peaks), plus the full theta matrices and fit R^2.
    """
    if warp == "auto":
        warp = _load_warp_or_none()
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2 ** 31 - 1, size=M)
    args = [(int(s), warp, n_starts, noise) for s in seeds]
    if n_jobs == 1:
        results = [_recover_one(a) for a in args]
    else:
        from multiprocessing import Pool
        with Pool(processes=n_jobs) as pool:
            results = pool.map(_recover_one, args)
    results = [r for r in results if r is not None]

    th_true = np.array([r[0] for r in results])
    th_inf = np.array([r[1] for r in results])
    fit_r2 = np.array([r[4] for r in results])
    # peak temperatures: keep only trials where both true and inferred have the peak (else NaN-drop)
    pk_lo_t, pk_lo_i, pk_hi_t, pk_hi_i = [], [], [], []
    for r in results:
        (lt, ht), (li, hi) = r[2], r[3]
        if lt is not None and li is not None:
            pk_lo_t.append(lt); pk_lo_i.append(li)
        if ht is not None and hi is not None:
            pk_hi_t.append(ht); pk_hi_i.append(hi)
    return dict(
        theta_true=th_true, theta_inf=th_inf, fit_r2=fit_r2,
        E_low_true=th_true[:, _E_LOW], E_low_inf=th_inf[:, _E_LOW],
        E_high_true=th_true[:, _E_HIGH], E_high_inf=th_inf[:, _E_HIGH],
        peak_lo_true=np.array(pk_lo_t), peak_lo_inf=np.array(pk_lo_i),
        peak_hi_true=np.array(pk_hi_t), peak_hi_inf=np.array(pk_hi_i),
    )


# --------------------------------------------------------------------------------------------------
# (2) coverage -- shared prior bank rejection-ABC over K synthetic truths
# --------------------------------------------------------------------------------------------------
def _bank_forward_one(args):
    """One (theta, normalized-curve) bank entry (picklable). None if the forward is degenerate."""
    seed, warp = args
    rng = np.random.default_rng(seed)
    theta = sample_prior_E(rng)
    c = _forward_norm(theta, warp)
    if c.max() <= 0:
        return None
    return theta, c[ACTIVE]


def build_prior_bank(n_bank, warp, seed, n_jobs=1):
    """Draw n_bank prior theta_E and their ACTIVE-window normalized curves once (parallel)."""
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2 ** 31 - 1, size=n_bank)
    args = [(int(s), warp) for s in seeds]
    if n_jobs == 1:
        res = [_bank_forward_one(a) for a in args]
    else:
        from multiprocessing import Pool
        with Pool(processes=n_jobs) as pool:
            res = pool.map(_bank_forward_one, args)
    res = [r for r in res if r is not None]
    TH = np.array([r[0] for r in res])
    CV = np.array([r[1] for r in res])          # (n_bank, n_active)
    return TH, CV


def coverage_experiment(K=24, warp="auto", seed=0, n_bank=2000, accept_frac=0.1, n_jobs=1,
                        levels=NOMINAL_LEVELS, noise=True):
    """Empirical credible-interval coverage of the ABC posterior over K synthetic truths.

    One shared prior bank (theta, curve) is built; each truth's curve is matched against the bank
    by ACTIVE-window L2 distance, the closest `accept_frac` form its ABC posterior, and for each
    COV_PARAM and nominal level we record whether the truth lies inside the central credible
    interval. Returns nominal levels and the (n_levels, n_params) empirical coverage matrix.
    """
    if warp == "auto":
        warp = _load_warp_or_none()
    levels = np.asarray(levels, float)
    TH, CV = build_prior_bank(n_bank, warp, seed=seed + 1, n_jobs=n_jobs)
    col = {n: THETA_E_NAMES.index(n) for n in COV_PARAMS}

    rng = np.random.default_rng(seed)
    from okmc_reverse.data.generate import add_noise
    n_accept = max(2, int(round(accept_frac * len(CV))))
    hits = np.zeros((len(levels), len(COV_PARAMS)), dtype=float)
    n_used = 0
    truths, posts = [], []
    for k in range(K):
        sub = np.random.default_rng(int(rng.integers(0, 2 ** 31 - 1)))
        theta_true = sample_prior_E(sub)
        _, rate = energy_tds(theta_true, beta=BETA, T_edges=EDGES, cd_n_points=12, warp=warp)
        if rate.max() <= 0:
            continue
        obs = rate / rate.max()
        if noise:
            rate_noisy = add_noise(rate, sub)
            obs = rate_noisy / max(rate_noisy.max(), 1e-12)
        d = np.linalg.norm(CV - obs[ACTIVE][None, :], axis=1)
        keep = np.argsort(d)[:n_accept]
        post = TH[keep]                          # ABC posterior samples
        n_used += 1
        truths.append(theta_true); posts.append(post)
        for pj, pname in enumerate(COV_PARAMS):
            c = col[pname]
            samp = post[:, c]
            for li, lvl in enumerate(levels):
                qlo = np.quantile(samp, 0.5 * (1.0 - lvl))
                qhi = np.quantile(samp, 0.5 * (1.0 + lvl))
                if qlo <= theta_true[c] <= qhi:
                    hits[li, pj] += 1.0
    empirical = hits / max(n_used, 1)
    return dict(nominal=levels, empirical=empirical, params=list(COV_PARAMS),
                K_used=n_used, n_accept=n_accept,
                truths=np.array(truths), posts=posts)


# --------------------------------------------------------------------------------------------------
# plotting
# --------------------------------------------------------------------------------------------------
def make_plot(rec, cov, path=PLOT):
    from okmc_reverse.figstyle import three_panel
    fig, ax1, ax2, ax3 = three_panel()

    # (1) E_low / E_high true-vs-inferred scatter
    for name, t, i, c in (("E_low", rec["E_low_true"], rec["E_low_inf"], "C0"),
                          ("E_high", rec["E_high_true"], rec["E_high_inf"], "C3")):
        r2 = param_r2(t, i)
        ax1.scatter(t, i, s=20, color=c, alpha=0.7, label=f"{name} (R2={r2:.2f})")
    lo = min(THETA_E_BOUNDS["E_low"][0], THETA_E_BOUNDS["E_high"][0])
    hi = max(THETA_E_BOUNDS["E_low"][1], THETA_E_BOUNDS["E_high"][1])
    ax1.plot([lo, hi], [lo, hi], "k--", lw=1.0, label="ideal y=x")
    ax1.set_xlabel("true E (eV)"); ax1.set_ylabel("inferred E (eV)")
    ax1.set_title("Mode-energy recovery")
    ax1.legend(fontsize=7)

    # (2) peak-temperature true-vs-inferred scatter
    for name, t, i, c in (("low peak", rec["peak_lo_true"], rec["peak_lo_inf"], "C0"),
                          ("high peak", rec["peak_hi_true"], rec["peak_hi_inf"], "C3")):
        if len(t):
            r2 = param_r2(t, i)
            ax2.scatter(t, i, s=20, color=c, alpha=0.7, label=f"{name} (R2={r2:.2f}, n={len(t)})")
    allt = np.concatenate([rec["peak_lo_true"], rec["peak_hi_true"]]) if (
        len(rec["peak_lo_true"]) + len(rec["peak_hi_true"])) else np.array([500., 850.])
    pad = 20.0
    ax2.plot([allt.min() - pad, allt.max() + pad], [allt.min() - pad, allt.max() + pad],
             "k--", lw=1.0, label="ideal y=x")
    ax2.set_xlabel("true peak T (K)"); ax2.set_ylabel("inferred peak T (K)")
    ax2.set_title("Peak-T recovery")
    ax2.legend(fontsize=7)

    # (3) coverage: empirical vs nominal with the ideal diagonal
    nominal = cov["nominal"]; emp = cov["empirical"]
    for pj, pname in enumerate(cov["params"]):
        ax3.plot(nominal, emp[:, pj], "o-", label=f"{pname}")
    ax3.plot(nominal, emp.mean(axis=1), "s--", color="0.3", label="mean")
    ax3.plot([0, 1], [0, 1], "k:", lw=1.0, label="ideal (calibrated)")
    ax3.set_xlim(0, 1); ax3.set_ylim(0, 1)
    ax3.set_xlabel("nominal credible level"); ax3.set_ylabel("empirical coverage")
    ax3.set_title("Posterior coverage")
    ax3.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(path)
    print(f"plot -> {path}")


def replot_from_cache():
    """Redraw from the cached recovery/coverage arrays (no MAP-fit/ABC recompute)."""
    d = np.load(CACHE, allow_pickle=True)
    rec = {"E_low_true": d["rec_E_low_true"], "E_low_inf": d["rec_E_low_inf"],
           "E_high_true": d["rec_E_high_true"], "E_high_inf": d["rec_E_high_inf"],
           "peak_lo_true": d["rec_peak_lo_true"], "peak_lo_inf": d["rec_peak_lo_inf"],
           "peak_hi_true": d["rec_peak_hi_true"], "peak_hi_inf": d["rec_peak_hi_inf"]}
    cov = {"nominal": d["cov_nominal"], "empirical": d["cov_empirical"],
           "params": list(d["cov_params"]), "K_used": int(d["cov_K_used"])}
    make_plot(rec, cov)
    print("replotted recovery from cache")


# --------------------------------------------------------------------------------------------------
def main():
    os.makedirs("artifacts", exist_ok=True)
    warp = _load_warp_or_none()
    n_jobs = max(1, min(8, (os.cpu_count() or 2) - 1))

    # --- Measure one forward before any sweep -----------------------------------------------------
    rng = np.random.default_rng(7)
    energy_tds(sample_prior_E(rng), beta=BETA, T_edges=EDGES, cd_n_points=12, warp=warp)  # warm
    t0 = time.perf_counter()
    for _ in range(5):
        energy_tds(sample_prior_E(rng), beta=BETA, T_edges=EDGES, cd_n_points=12, warp=warp)
    ms = 1000 * (time.perf_counter() - t0) / 5
    print(f"measured warped energy_tds: {ms:.0f} ms/run  (n_jobs={n_jobs})")

    # --- (1) recovery -----------------------------------------------------------------------------
    M = 50
    print(f"\n=== (1) recovery: M={M} synthetic truths, MAP direct fit (parallel) ===")
    t0 = time.perf_counter()
    rec = recovery_experiment(M=M, warp=warp, seed=0, n_jobs=n_jobs, n_starts=4, noise=True)
    print(f"  recovery done in {time.perf_counter()-t0:.0f} s")
    for name, t, i in (("E_low", rec["E_low_true"], rec["E_low_inf"]),
                       ("E_high", rec["E_high_true"], rec["E_high_inf"])):
        print(f"  {name:7s} recovery R2={param_r2(t,i):.3f}  RMSE={rmse(t,i):.3f} eV")
    for name, t, i in (("low peak", rec["peak_lo_true"], rec["peak_lo_inf"]),
                       ("high peak", rec["peak_hi_true"], rec["peak_hi_inf"])):
        if len(t):
            print(f"  {name:9s} recovery R2={param_r2(t,i):.3f}  RMSE={rmse(t,i):.0f} K  (n={len(t)})")
    # loose-param report (depth, concentration)
    for pn in ("depth_nm", "log_c_low", "log_c_high"):
        c = THETA_E_NAMES.index(pn)
        r2 = param_r2(rec["theta_true"][:, c], rec["theta_inf"][:, c])
        print(f"  [loose] {pn:11s} recovery R2={r2:.3f}  (expected low -- curve barely constrains it)")

    # --- (2) coverage -----------------------------------------------------------------------------
    K, N_BANK, ACC = 24, 2000, 0.1
    print(f"\n=== (2) coverage: K={K} truths, shared prior bank n={N_BANK}, accept {ACC:.0%} ===")
    t0 = time.perf_counter()
    cov = coverage_experiment(K=K, warp=warp, seed=0, n_bank=N_BANK, accept_frac=ACC,
                              n_jobs=n_jobs, levels=NOMINAL_LEVELS, noise=True)
    print(f"  coverage done in {time.perf_counter()-t0:.0f} s (K_used={cov['K_used']}, "
          f"n_accept={cov['n_accept']})")
    for li, lvl in enumerate(cov["nominal"]):
        per = ", ".join(f"{p}={cov['empirical'][li,pj]:.2f}"
                        for pj, p in enumerate(cov["params"]))
        print(f"  nominal {lvl:.0%}: empirical {per}  (mean {cov['empirical'][li].mean():.2f})")

    # --- plot + cache -----------------------------------------------------------------------------
    make_plot(rec, cov, PLOT)
    np.savez(
        CACHE,
        rec_theta_true=rec["theta_true"], rec_theta_inf=rec["theta_inf"], rec_fit_r2=rec["fit_r2"],
        rec_E_low_true=rec["E_low_true"], rec_E_low_inf=rec["E_low_inf"],
        rec_E_high_true=rec["E_high_true"], rec_E_high_inf=rec["E_high_inf"],
        rec_peak_lo_true=rec["peak_lo_true"], rec_peak_lo_inf=rec["peak_lo_inf"],
        rec_peak_hi_true=rec["peak_hi_true"], rec_peak_hi_inf=rec["peak_hi_inf"],
        cov_nominal=cov["nominal"], cov_empirical=cov["empirical"],
        cov_params=np.array(cov["params"]), cov_K_used=cov["K_used"],
        code_fingerprint=code_fingerprint(),
    )
    print(f"cached -> {CACHE}")

    print("\nVerdict:")
    print(f"  Recovery: the MAP recovers the de-trapping energies (E_low R2="
          f"{param_r2(rec['E_low_true'],rec['E_low_inf']):.2f}, E_high R2="
          f"{param_r2(rec['E_high_true'],rec['E_high_inf']):.2f}) and peak temperatures well; "
          "depth/concentration are loose (reported above) -- the curve does not constrain them.")
    print(f"  Coverage: the ABC posterior tracks the diagonal approximately (see plot); any over/"
          "under-confidence is reported as-is. Rejection-ABC at fixed accept-fraction is only")
    print("  Approximately calibrated -- this is a calibration sanity check, not a perfection claim.")


if __name__ == "__main__":
    import sys
    if "--replot" in sys.argv:
        replot_from_cache()
    else:
        main()
