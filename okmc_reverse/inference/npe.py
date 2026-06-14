"""Neural Posterior Estimation (NPE) over the (theta, TDS) inverse problem (sbi 0.26.1).

The amortized posterior q(theta | embedding(x)) is a normalizing-flow conditional density
estimator trained with sbi's NPE, using a CurveEmbedding 1D-CNN as the x-embedding net and a
BoxUniform prior over THETA_BOUNDS. Curves are log1p-compressed (they span decades) before
training/inference; theta is z-scored internally by sbi.
"""
from __future__ import annotations

import numpy as np
import torch
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform

from ..config.parameterization import THETA_NAMES, THETA_BOUNDS
from .embedding import CurveEmbedding, MultiCurveEmbedding


def build_prior() -> BoxUniform:
    """BoxUniform prior over THETA_BOUNDS, in THETA_NAMES order."""
    lo = torch.tensor([THETA_BOUNDS[n][0] for n in THETA_NAMES], dtype=torch.float32)
    hi = torch.tensor([THETA_BOUNDS[n][1] for n in THETA_NAMES], dtype=torch.float32)
    return BoxUniform(low=lo, high=hi)


def preprocess_x(X) -> torch.Tensor:
    """log1p-compress the (decade-spanning) TDS curve(s) and cast to float32.

    Shape is preserved, so this handles both the single-curve and multi-beta layouts:
      single : (n_T,) or (B, n_T)
      multi  : (K, n_T) or (B, K, n_T)
    """
    return torch.as_tensor(
        np.log1p(np.maximum(np.asarray(X, dtype=float), 0.0)), dtype=torch.float32
    )


def train_npe(Theta, X, *, out_dim: int = 16, max_epochs: int | None = None, seed: int = 0,
              prior=None):
    """Train an amortized NPE posterior q(theta | embedding(x)) on (Theta, X).

    Dispatches on the X layout so the same call covers both inverse problems with an
    otherwise identical flow (same configs, same architecture -- only the channel count
    differs), which is what makes the single-vs-multi OED comparison fair:
      X.ndim == 2  (N, n_T)     -> single-curve CurveEmbedding      (1 channel)
      X.ndim == 3  (N, K, n_T)  -> multi-beta MultiCurveEmbedding   (K channels)

    sbi 0.26.1 API (matched to the installed version, verified for non-flat x): sbi prepends
    a (per-element) standardizing net to the embedding and feeds the observation through it
    unflattened -- ``get_numel`` calls ``embedding(batch_y[:1])`` and the estimator stores
    ``condition_shape = batch_y[0].shape``. So a (N, K, n_T) x flows as (B, K, n_T) straight
    into MultiCurveEmbedding; no manual reshape to (N, K*n_T) is needed.

      density_estimator = posterior_nn(model="nsf", embedding_net=<emb>)
      inference = NPE(prior=prior, density_estimator=density_estimator)
      inference.append_simulations(theta, x).train(max_num_epochs=...)
      posterior = inference.build_posterior()   # DirectPosterior

    Theta : (N, 7) array of theta in physical units (matched to THETA_BOUNDS order).
    X     : (N, n_T) single-curve or (N, K, n_T) multi-beta raw TDS; log1p-compressed.
    out_dim : embedding-net output width (the summary dimension fed to the flow).
    max_epochs : cap on training epochs (sbi also early-stops on the validation loss);
                 default None -> sbi's internal cap (early stopping governs).
    prior : the BoxUniform prior over theta. Default None -> build_prior() (the (n,m)
            THETA_BOUNDS), so the existing single/multi-beta path is unchanged. The energy-NPE
            passes prior=energy_spectrum.build_prior_E() because theta_E has different bounds;
            training with the wrong support would clip/distort the posterior.
    Returns (posterior, info) where info carries the embedding dim, channel count, epoch cap.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    theta = torch.as_tensor(np.asarray(Theta, dtype=float), dtype=torch.float32)
    x = preprocess_x(X)
    if x.ndim == 3:
        n_curves, n_T = int(x.shape[1]), int(x.shape[2])
        embedding = MultiCurveEmbedding(n_in=n_T, n_curves=n_curves, out_dim=out_dim)
    elif x.ndim == 2:
        n_curves, n_T = 1, int(x.shape[1])
        embedding = CurveEmbedding(n_in=n_T, out_dim=out_dim)
    else:
        raise ValueError(f"X must be (N, n_T) or (N, K, n_T); got ndim={x.ndim}")

    if prior is None:
        prior = build_prior()
    # Small flow: the dataset is tiny (~1000), so keep hidden_features/transforms modest.
    density_estimator = posterior_nn(
        model="nsf",
        embedding_net=embedding,
        hidden_features=32,
        num_transforms=3,
    )
    inference = NPE(prior=prior, density_estimator=density_estimator, show_progress_bars=False)
    inference.append_simulations(theta, x)
    train_kwargs = {} if max_epochs is None else {"max_num_epochs": int(max_epochs)}
    inference.train(**train_kwargs)
    posterior = inference.build_posterior()

    info = {"out_dim": out_dim, "max_epochs": max_epochs, "n_T": n_T,
            "n_curves": n_curves, "seed": seed}
    return posterior, info


def posterior_samples(posterior, x, n: int = 1000) -> np.ndarray:
    """Draw n posterior theta samples conditioned on a single (raw) observation x.

    x : the observation for one config, as either
          single-curve : (n_T,)
          multi-beta    : (K, n_T)   -- the beta-family stack
    log1p-compressed before conditioning; the event shape is preserved (the multi-beta
    posterior was trained with condition_shape (K, n_T), so the obs must keep that shape).
    sbi's DirectPosterior.sample takes the observation via the `x` keyword -> (n, 7) tensor.
    """
    x_arr = np.asarray(x, dtype=float)
    # Single curve may arrive flattened/odd-shaped -> collapse to (n_T,); the (K, n_T)
    # multi-beta stack is passed through unchanged so its event shape matches the flow.
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(-1)
    x_t = preprocess_x(x_arr)
    samples = posterior.sample((n,), x=x_t, show_progress_bars=False)
    return samples.detach().cpu().numpy()
