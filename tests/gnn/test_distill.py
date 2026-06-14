# tests/gnn/test_distill.py
"""TDD tests for the tau symbolic-distillation module (okmc_reverse.gnn.distill).

The headline scientific guard — the partial-correlation test rejects a planted pure-n descriptor
(phi = n) — is exercised on a synthetic fixed dataset, so it runs fast and is fully deterministic.
"""
from __future__ import annotations

import numpy as np
import pytest

from okmc_reverse.gnn import distill as D


# --------------------------------------------------------------------------- #
# synthetic fixed dataset
# --------------------------------------------------------------------------- #
def _synthetic_ds(seed: int = 0) -> dict:
    """A small deterministic dataset where Delta E_d is driven by a true geometry feature.

    We build clusters over n = 2..8, each with a few morphologies indexed by a "compactness" value
    in (0, 1].  The de-trapping label is E_d = base(n) - DELTA * (1 - lambda) + small(m), so the
    true collapse coordinate is `lambda`, and `n` alone should not explain the residual shift once
    n is controlled for.  Feature columns match the real dataset order.
    """
    rng = np.random.default_rng(seed)
    DELTA = 0.5
    feature_names = ["lambda", "kappa2", "f_coord", "angle_mean", "angle_var"]

    cluster_n = []
    lam_list = []
    kap_list = []
    fco_list = []
    am_list = []
    av_list = []
    # graph stubs (not used by the partial-corr path, but kept for API completeness)
    node_feat = []
    edge_index = []
    edge_feat = []

    for n in range(2, 9):
        # several compactness levels per n, including a max-compact reference (lambda = 1.0)
        lambdas = np.linspace(0.5, 1.0, 5)
        for lam in lambdas:
            cluster_n.append(n)
            lam_list.append(float(lam))
            kap_list.append(float(1.0 - lam))          # anti-correlated proxy
            fco_list.append(float(0.2 + 0.3 * lam))
            am_list.append(float(-0.3 * lam))
            av_list.append(float(0.1 * (1 - lam)))
            node_feat.append(np.zeros((n, 2)))
            edge_index.append(np.zeros((0, 2), dtype=np.int64))
            edge_feat.append(np.zeros((0, 2)))

    nC = len(cluster_n)
    cluster_n = np.asarray(cluster_n, dtype=np.int64)
    feats = np.column_stack([lam_list, kap_list, fco_list, am_list, av_list]).astype(float)

    # flat examples: m = 1..M(n) with M(n) = n
    ex_cid, ex_n, ex_m, ex_frac, ex_label = [], [], [], [], []
    for c in range(nC):
        n = int(cluster_n[c])
        lam = feats[c, 0]
        M = n
        for m in range(1, M + 1):
            ex_cid.append(c)
            ex_n.append(n)
            ex_m.append(m)
            ex_frac.append(m / M)
            base = 1.0 + 0.05 * n
            label = base - DELTA * (1.0 - lam) - 0.02 * m + 0.001 * rng.standard_normal()
            ex_label.append(label)

    split = np.zeros(nC, dtype=np.int64)        # all train (deterministic; splits not under test)
    return {
        "node_feat": node_feat,
        "edge_index": edge_index,
        "edge_feat": edge_feat,
        "cluster_id": np.asarray(ex_cid, dtype=np.int64),
        "n": np.asarray(ex_n, dtype=np.int64),
        "m": np.asarray(ex_m, dtype=np.int64),
        "frac": np.asarray(ex_frac, dtype=float),
        "label": np.asarray(ex_label, dtype=float),
        "split": split,
        "is_extrap": (cluster_n > 6).astype(np.int64),
        "cluster_n": cluster_n,
        "cluster_features": feats,
        "feature_names": feature_names,
        "n_clusters": nC,
        "n_examples": len(ex_cid),
    }


# --------------------------------------------------------------------------- #
# determinism
# --------------------------------------------------------------------------- #
def test_search_is_deterministic():
    ds = _synthetic_ds(seed=0)
    z = np.zeros(ds["n_clusters"])  # z not needed for determinism of the search
    r1 = D.search_tau(ds, z)
    r2 = D.search_tau(ds, z)
    assert r1.formula == r2.formula
    assert r1.collapse_r2_inrange == pytest.approx(r2.collapse_r2_inrange)
    assert np.allclose(r1.tau, r2.tau)


def test_candidate_library_is_guarded():
    """sqrt of negatives and divide-by-zero never leak NaN/inf into the candidate set."""
    ds = _synthetic_ds()
    names = ds["feature_names"]
    feats = ds["cluster_features"]
    features = {k: feats[:, names.index(k)] for k in D.BASE_FEATURES}
    cands = D.build_candidates(features)
    assert len(cands) > 5
    for c in cands:
        assert np.all(np.isfinite(c.values))
        assert np.ptp(c.values) > 0  # no constants


# --------------------------------------------------------------------------- #
# headline guard: partial correlation rejects a planted pure-n descriptor
# --------------------------------------------------------------------------- #
def test_partial_corr_rejects_pure_n():
    """phi = n must not survive the partial-correlation control for n, m.

    A pure-size descriptor has all its apparent collapse power explained away by n; the residual
    partial correlation after regressing out [1, n, m] must collapse to ~0 -> survives == False.
    """
    ds = _synthetic_ds()
    nC = ds["n_clusters"]
    cluster_n = ds["cluster_n"].astype(float)

    # planted pure-n descriptor: tau built purely from n
    ref = D._compact_reference_per_n(ds)
    compact_mask = np.zeros(nC, dtype=bool)
    compact_mask[list(ref.values())] = True
    tau_n, _ = D.phi_to_tau(cluster_n, compact_mask)

    cd = D.build_collapse(ds, tau_n, np.ones(nC, dtype=bool))
    survives, r_partial, r_raw = D.partial_corr_survives(cd)
    assert survives is False, f"pure-n descriptor wrongly survived (r_partial={r_partial:.3f})"


def test_partial_corr_accepts_true_geometry():
    """The true generating feature (lambda) must survive the partial-correlation control."""
    ds = _synthetic_ds()
    nC = ds["n_clusters"]
    names = ds["feature_names"]
    lam = ds["cluster_features"][:, names.index("lambda")]

    ref = D._compact_reference_per_n(ds)
    compact_mask = np.zeros(nC, dtype=bool)
    compact_mask[list(ref.values())] = True
    tau_lam, _ = D.phi_to_tau(lam, compact_mask)

    cd = D.build_collapse(ds, tau_lam, np.ones(nC, dtype=bool))
    survives, r_partial, r_raw = D.partial_corr_survives(cd)
    assert survives is True, f"true geometry feature failed to survive (r_partial={r_partial:.3f})"


def test_collapse_recovers_planted_delta():
    """On the synthetic data the collapse is tight and the slope sign matches the planted law.

    The collapse is E_d(G) - E_d(G_compact) vs (1 - tau).  The planted law
    E_d = base - DELTA*(1 - lambda) makes ramified (low-lambda, high (1-tau)) clusters lower in
    energy, so Delta E_d falls as (1 - tau) rises: the slope is negative.  tau is an affine rescale
    of lambda over [0.5, 1.0] so the magnitude is DELTA/2 = 0.25 (the rescale stretches 1-lambda by 2).
    The key claim under test is the near-perfect collapse R^2 (a single line explains all n).
    """
    ds = _synthetic_ds()
    nC = ds["n_clusters"]
    names = ds["feature_names"]
    lam = ds["cluster_features"][:, names.index("lambda")]
    ref = D._compact_reference_per_n(ds)
    compact_mask = np.zeros(nC, dtype=bool)
    compact_mask[list(ref.values())] = True
    tau_lam, _ = D.phi_to_tau(lam, compact_mask)
    r2, slope = D.collapse_score(ds, tau_lam, np.ones(nC, dtype=bool))
    assert r2 > 0.9
    assert slope == pytest.approx(-0.25, abs=0.05)


def test_beat_baseline_fields_present():
    """search_tau reports all guard fields the controller consumes."""
    ds = _synthetic_ds()
    z = ds["cluster_features"][:, 0] + 0.01 * np.arange(ds["n_clusters"])  # z correlated with lambda
    res = D.search_tau(ds, z)
    for attr in [
        "formula", "collapse_r2_inrange", "delta_e", "corr_pearson_tau_z",
        "corr_spearman_tau_z", "beat_n_alone", "beat_lambda_alone",
        "partial_survives", "dominant_feature", "r2_n_alone", "r2_lambda_alone",
    ]:
        assert hasattr(res, attr)
    assert isinstance(res.beat_n_alone, bool)
    assert isinstance(res.partial_survives, bool)
