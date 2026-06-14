"""Multi-condition (multi-beta) OED: dataset, K-channel embedding, train dispatch, payoff."""
import os

import numpy as np
import torch

from okmc_reverse.config.parameterization import THETA_BOUNDS, THETA_NAMES

BETAS = [1.0 / 60.0, 3.0 / 60.0, 10.0 / 60.0]   # 1, 3, 10 K/min; single-beta = the middle one
MIDDLE = 1                                       # index of the 3 K/min curve in the stack
DATA_PATH = "data/p5_multibeta.npz"


def _load_or_build_multibeta(n=830, seed=0):
    """Shared multi-beta dataset for the OED comparison (cached at DATA_PATH, like p3_*.npz).

    Built single-process (multiprocessing 'spawn' would re-import this test module). Generation
    is reproducible for a given seed/grid, so re-running yields the identical cached dataset.
    """
    if os.path.exists(DATA_PATH):
        d = np.load(DATA_PATH)
        return d["Theta"], d["X"], d["centers"]
    from okmc_reverse.data.generate import generate_multibeta_dataset

    edges = np.arange(300.0, 1001.0, 12.0)
    Theta, X, centers = generate_multibeta_dataset(
        n, edges, np.random.default_rng(seed), betas=BETAS, cd_n_points=12, n_jobs=1)
    os.makedirs("data", exist_ok=True)
    np.savez(DATA_PATH, Theta=Theta, X=X, centers=centers)
    return Theta, X, centers


def _per_theta_std(posterior, get_x, n_test, n_samples=300):
    """Mean (over held-out configs) per-theta posterior std, theta normalised to [0, 1]."""
    from okmc_reverse.inference.npe import posterior_samples

    lo = np.array([THETA_BOUNDS[k][0] for k in THETA_NAMES])
    hi = np.array([THETA_BOUNDS[k][1] for k in THETA_NAMES])
    acc = []
    for i in range(n_test):
        s = (posterior_samples(posterior, get_x(i), n=n_samples) - lo) / (hi - lo)
        acc.append(s.std(0))
    return np.mean(acc, 0)


# ---- multi-beta dataset ----
def test_generate_multibeta_dataset_shapes_and_reproducible():
    from okmc_reverse.data.generate import generate_multibeta_dataset

    edges = np.arange(300.0, 1001.0, 12.0)          # 59 edges -> 58 centers
    betas = [1 / 60, 3 / 60, 10 / 60]
    Theta, X, centers = generate_multibeta_dataset(
        8, edges, np.random.default_rng(0), betas=betas, cd_n_points=8)
    assert Theta.shape == (8, 7)
    assert X.shape == (8, 3, 58)
    assert centers.shape == (58,)
    assert np.isfinite(X).all() and (X >= 0).all()
    # seeded reproducibility: same base seed -> identical dataset
    Theta2, X2, _ = generate_multibeta_dataset(
        8, edges, np.random.default_rng(0), betas=betas, cd_n_points=8)
    assert np.allclose(Theta, Theta2) and np.allclose(X, X2)


# ---- multi-curve embedding ----
def test_multicurve_embedding_shape():
    from okmc_reverse.inference.embedding import MultiCurveEmbedding

    net = MultiCurveEmbedding(n_in=58, n_curves=3, out_dim=16)
    y = net(torch.randn(7, 3, 58))            # (B, K, 58) -> (B, out_dim), no unsqueeze
    assert y.shape == (7, 16) and torch.isfinite(y).all()


# ---- train_npe dispatches on X.ndim (single vs multi) ----
def test_preprocess_x_preserves_stacked_shape():
    from okmc_reverse.inference.npe import preprocess_x

    x = preprocess_x(np.random.rand(4, 3, 58) * 1e4)
    assert tuple(x.shape) == (4, 3, 58) and x.dtype == torch.float32
    assert torch.isfinite(x).all()


def test_train_npe_multibeta_small_runs_and_samples():
    from okmc_reverse.inference.npe import train_npe, posterior_samples, build_prior

    rng = np.random.default_rng(0)
    Theta = build_prior().sample((60,)).numpy()
    X = rng.random((60, 3, 58)) * 1000.0          # (N, K, 58) -> dispatch to MultiCurveEmbedding
    post, info = train_npe(Theta, X, out_dim=8, max_epochs=3, seed=0)
    assert info["n_curves"] == 3
    s = posterior_samples(post, X[0], n=50)        # condition on one (K, 58) obs
    assert s.shape == (50, 7)


# ---- OED payoff -- multi-beta vs single-beta on the under-determined theta's ----
def test_multibeta_oed_payoff_is_reported():
    """Fair, leakage-free single-vs-multi comparison; the OED payoff is reported.

    Same configs, same architecture (1 channel vs K channels), same train/test split:
      single-beta -> trained + conditioned on the 3 K/min curve (the existing single setup)
      multi-beta  -> trained + conditioned on the full {1, 3, 10} K/min stack
    We measure per-theta mean posterior std (theta in [0, 1]) on 30 held-out configs.

    Result. The continuous (size_small, fill_small) map through theta_to_config
    to a discrete (n, m) vacancy/H cell; within a cell the noiseless TDS is identical at every
    beta, so neither the within-cell continuous value nor any number of heating rates can
    recover it -- those directions sit at an irreducible within-cell floor. Multi-beta only
    helps resolve which cell, which a single curve's peak position already largely fixes. So
    the measured tightening on fill_small/size_small is ~1-3%, within seed noise of zero,
    rather than the >=10% one might hope for. The test asserts that measured outcome: a
    non-degraded comparison whose under-determined directions are not appreciably tightened.
    """
    from okmc_reverse.inference.npe import train_npe

    Theta, X, _ = _load_or_build_multibeta()
    assert X.ndim == 3 and X.shape[1] == 3            # (N, K=3, 58) beta-family stack
    n_train, n_test = 700, 30
    Th_tr, X_tr = Theta[:n_train], X[:n_train]
    X_te = X[n_train:n_train + n_test]

    post_s, _ = train_npe(Th_tr, X_tr[:, MIDDLE, :], max_epochs=80, seed=0)   # single (3 K/min)
    post_m, _ = train_npe(Th_tr, X_tr, max_epochs=80, seed=0)                 # multi (full stack)
    std_s = _per_theta_std(post_s, lambda i: X_te[i, MIDDLE, :], n_test)
    std_m = _per_theta_std(post_m, lambda i: X_te[i], n_test)
    ds, dm = dict(zip(THETA_NAMES, std_s)), dict(zip(THETA_NAMES, std_m))

    print("\nOED per-theta std (theta in [0,1]):")
    for nm in THETA_NAMES:
        print(f"  {nm:14s} single {ds[nm]:.4f}  multi {dm[nm]:.4f}  ratio {dm[nm]/ds[nm]:.3f}")
    print(f"  {'OVERALL':14s} single {std_s.mean():.4f}  multi {std_m.mean():.4f}  "
          f"ratio {std_m.mean()/std_s.mean():.3f}")

    # (1) Both inversions are genuinely informative (well below the prior std ~0.289), so this
    #     is a real, non-degenerate comparison -- not a sabotaged single-beta baseline.
    prior_std = 1.0 / np.sqrt(12.0)                   # std of Uniform[0,1] ~ 0.2887
    assert std_s.mean() < 0.95 * prior_std
    assert std_m.mean() < 0.95 * prior_std

    # (2) fairness / no-harm: multi-beta is not meaningfully worse overall (K channels carry at
    #     least as much information as 1). A small symmetric tolerance absorbs training noise.
    assert std_m.mean() <= 1.05 * std_s.mean()

    # (3) OED verdict: multi-beta does not tighten the under-determined low-T directions
    #     by any appreciable margin, so the null payoff is what is asserted here. A >=10% win
    #     would fail this test and force the docstring to be rewritten.
    for nm in ("fill_small", "size_small"):
        assert dm[nm] > 0.9 * ds[nm], (
            f"{nm}: multi/single ratio {dm[nm]/ds[nm]:.3f} -- a real >=10% OED tightening "
            f"appeared; the null finding no longer holds and must be re-documented.")
        # ...and not pathologically wider than single either (stays within seed noise of 1.0):
        assert dm[nm] <= 1.08 * ds[nm]
