import numpy as np
import torch

from okmc_reverse.inference.npe import build_prior, preprocess_x


def test_prior_and_preprocess():
    prior = build_prior()
    s = prior.sample((5,))
    assert tuple(s.shape) == (5, 7)
    x = preprocess_x(np.random.rand(4, 58) * 1e4)
    assert x.shape == (4, 58) and x.dtype == torch.float32 and torch.isfinite(x).all()


def test_train_npe_small_runs_and_samples():
    from okmc_reverse.inference.npe import train_npe, posterior_samples

    rng = np.random.default_rng(0)
    Theta = build_prior().sample((60,)).numpy()
    X = rng.random((60, 58)) * 1000.0
    post, info = train_npe(Theta, X, out_dim=8, max_epochs=3, seed=0)
    s = posterior_samples(post, X[0], n=50)
    assert s.shape == (50, 7)


def test_npe_posterior_width_reflects_identifiability():
    from okmc_reverse.data.generate import load_dataset
    from okmc_reverse.inference.npe import train_npe, posterior_samples
    from okmc_reverse.config.parameterization import THETA_NAMES, THETA_BOUNDS

    Th, X, _ = load_dataset("data/p3_prototype.npz")
    lo = np.array([THETA_BOUNDS[n][0] for n in THETA_NAMES])
    hi = np.array([THETA_BOUNDS[n][1] for n in THETA_NAMES])
    post, _ = train_npe(Th[:800], X[:800], max_epochs=60, seed=0)
    stds = []  # per-component mean posterior std over 30 test curves (theta normalised to [0,1])
    for x in X[800:830]:
        s = (posterior_samples(post, x, n=300) - lo) / (hi - lo)
        stds.append(s.std(0))
    stds = np.mean(stds, 0)
    d = dict(zip(THETA_NAMES, stds))
    # the small-cluster concentration is identifiable (tight) vs the degenerate large-cluster size
    assert d["log10_C_small"] < d["size_large"]
    assert d["log10_C_small"] < 0.22  # genuinely informative, not just the prior (~0.29)


def test_sbc_runs_and_is_not_catastrophic():
    from sbi.diagnostics import run_sbc
    from okmc_reverse.data.generate import load_dataset
    from okmc_reverse.inference.npe import train_npe, preprocess_x

    Th, X, _ = load_dataset("data/p3_prototype.npz")
    post, _ = train_npe(Th[:800], X[:800], max_epochs=60, seed=0)
    thetas = torch.as_tensor(Th[800:870], dtype=torch.float32)
    xs = preprocess_x(X[800:870])
    # sbi 0.26.1: run_sbc(thetas, xs, posterior, num_posterior_samples=...) -> (ranks, dap)
    ranks, _ = run_sbc(thetas, xs, post, num_posterior_samples=200, show_progress_bar=False)
    ranks = np.asarray(ranks)
    # not all ranks piled at the edges (ranks in [0, num_posterior_samples])
    frac_extreme = ((ranks < 5) | (ranks > 195)).mean()
    print(f"\nSBC frac_extreme = {frac_extreme:.4f}")
    assert frac_extreme < 0.6
