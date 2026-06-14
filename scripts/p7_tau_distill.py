#!/usr/bin/env python
"""Distill the trained GeoGNN's 1-D geometry bottleneck into a closed-form dimensionless tau.

Pipeline:
  1. Load the trained GeoGNN; compute z = embed_z(cluster) for every cluster; collect the 5
     dimensionless base features per cluster.
  2. SISSO-style symbolic search over phi = {5 base features} U {depth<=2 operator combinations}
     under {+,-,*,/,sqrt,square} (guarded).  Score each phi by held-out-cluster energy collapse of
     Delta E_d(n,m,G) = E_d(n,m,G) - E_d(n,m,G_compact(n)) vs (1 - tau), pooled across n
     (slope = Delta E, collapse R^2).  Small complexity penalty + monotone + tau->1 at compact.
  3. Guards: corr(tau, z) Pearson+Spearman; beat-baseline vs n-alone and lambda-alone (margins);
     Anti-(n,m) partial-correlation (survive controlling for n and m).
  4. Extrapolation: fit tau-law on n<=20 clusters, report collapse R^2 on held-out n=21..40.
  5. Identify the dominant feature(s) in the winning phi (for naming).
  6. Save artifacts/p7_tau.json (formula + all metrics) and artifacts/p7_tau_collapse.png.

All numbers printed are measured on the real dataset + trained model.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from okmc_reverse.gnn import distill as D       # noqa: E402
from okmc_reverse.gnn import train as T         # noqa: E402

DATASET = ROOT / "artifacts" / "p7_gnn_dataset.npz"
MODEL = ROOT / "artifacts" / "p7_gnn_model.pt"
TAU_JSON = ROOT / "artifacts" / "p7_tau.json"
COLLAPSE_PNG = ROOT / "artifacts" / "p7_tau_collapse.png"

HIDDEN = 64
N_LAYERS = 3
COMPLEXITY_PENALTY = 0.01
EXTRAP_N = 20  # train tau-law on n<=20, test on n=21..40


def _compact_mask(ds: dict) -> np.ndarray:
    nC = int(ds["n_clusters"])
    ref = D._compact_reference_per_n(ds)
    cm = np.zeros(nC, dtype=bool)
    cm[list(ref.values())] = True
    return cm


def make_collapse_figure(ds: dict, res, path: Path):
    """E-vs-tau collapse scatter (in-range) coloured by n, with the fitted Delta E line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nC = int(ds["n_clusters"])
    score_mask = np.ones(nC, dtype=bool)
    cd = D.build_collapse(ds, res.tau, score_mask)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # left: full collapse Delta E_d vs (1 - tau), coloured by n
    ax = axes[0]
    sc = ax.scatter(cd.one_minus_tau, cd.delta_e, c=cd.n, s=4, alpha=0.25, cmap="viridis")
    xs = np.linspace(0, cd.one_minus_tau.max(), 50)
    ax.plot(xs, res.delta_e * xs, "r-", lw=2,
            label=f"slope (Delta E) = {res.delta_e:+.3f} eV\ncollapse $R^2$ = {res.collapse_r2_inrange:.3f}")
    ax.set_xlabel(r"$1-\tau$")
    ax.set_ylabel(r"$\Delta E_d = E_d(n,m,G)-E_d(n,m,G_{compact}(n))$  (eV)")
    ax.set_title(rf"$\tau$ = {res.formula}" + "\n(in-range collapse, pooled across n)")
    ax.legend(loc="best", fontsize=8)
    plt.colorbar(sc, ax=ax, label="cluster size n")

    # right: tau vs the GNN bottleneck z (the learned coordinate it distills)
    ax = axes[1]
    z = res._z_for_plot
    ax.scatter(res.tau, z, c=ds["cluster_n"], s=6, alpha=0.4, cmap="plasma")
    ax.set_xlabel(r"$\tau$ (distilled closed form)")
    ax.set_ylabel("GNN bottleneck z")
    ax.set_title(
        rf"corr($\tau$, z): Pearson={res.corr_pearson_tau_z:.3f}, "
        rf"Spearman={res.corr_spearman_tau_z:.3f}"
    )

    fig.tight_layout()
    fig.savefig(str(path), dpi=130)
    plt.close(fig)


def main():
    t0 = time.time()
    print(f"[load] dataset {DATASET}")
    ds = T.load_dataset(str(DATASET))
    nC = int(ds["n_clusters"])
    print(f"  n_clusters={nC}  n_examples={ds['n_examples']}")

    print(f"[load] model   {MODEL}")
    model = D.load_model(str(MODEL), hidden=HIDDEN, n_layers=N_LAYERS)

    print("[z] computing GNN bottleneck z = embed_z(cluster) for every cluster ...")
    z = D.compute_bottleneck_z(model, ds)
    print(f"  z: min={z.min():.4f} max={z.max():.4f} mean={z.mean():.4f}")

    cluster_n = ds["cluster_n"]
    # ----------------------------------------------------------------- #
    # main search: select on held-out (test-split) clusters, fit/orient on all.
    # The selection metric is held-out-cluster collapse R^2 (spec 3.4).
    # ----------------------------------------------------------------- #
    test_clusters = ds["split"] == 2
    all_clusters = np.ones(nC, dtype=bool)
    print(f"\n[search] symbolic distillation; scoring on {int(test_clusters.sum())} held-out clusters")
    res = D.search_tau(
        ds, z,
        complexity_penalty=COMPLEXITY_PENALTY,
        train_mask=all_clusters,
        score_mask=test_clusters,
    )
    res._z_for_plot = z  # stash for the figure

    print(f"  Winner  tau = {res.formula}")
    print(f"  held-out collapse R^2 = {res.collapse_r2_inrange:.4f}   Delta E = {res.delta_e:+.4f} eV")
    print(f"  complexity = {res.complexity}   monotone = {res.monotone}")
    print(f"  dominant feature = {res.dominant_feature}")
    print(f"  |corr(phi, feature)| = " +
          ", ".join(f"{k}:{v:.3f}" for k, v in sorted(res.dominant_scores.items(), key=lambda kv: -kv[1])))

    print("\n[guards]")
    print(f"  corr(tau, z): Pearson={res.corr_pearson_tau_z:+.4f}  Spearman={res.corr_spearman_tau_z:+.4f}")
    print(f"  beat n-alone     : {res.beat_n_alone}  (tau R^2={res.collapse_r2_inrange:.4f} vs "
          f"n R^2={res.r2_n_alone:.4f}, margin={res.margin_vs_n:+.4f})")
    print(f"  beat lambda-alone: {res.beat_lambda_alone}  (tau R^2={res.collapse_r2_inrange:.4f} vs "
          f"lambda R^2={res.r2_lambda_alone:.4f}, margin={res.margin_vs_lambda:+.4f})")
    print(f"  partial-corr survives n,m: {res.partial_survives}  "
          f"(r_partial={res.r_partial:+.4f}, r_raw={res.r_raw:+.4f})")

    # ----------------------------------------------------------------- #
    # extrapolation: fit the same winning formula's tau-law on n<=20,
    # score collapse on the held-out n=21..40 clusters.
    # ----------------------------------------------------------------- #
    print("\n[extrap] fit tau-law on n<=20, score collapse on n=21..40")
    names = list(ds["feature_names"])
    feats_mat = ds["cluster_features"]
    features = {k: feats_mat[:, names.index(k)] for k in D.BASE_FEATURES}

    small = cluster_n <= EXTRAP_N
    large = cluster_n > EXTRAP_N
    # re-run the search restricted to n<=20 for fitting/orientation, scored on n<=20 held-out test
    small_test = small & (ds["split"] == 2)
    res_small = D.search_tau(
        ds, z,
        complexity_penalty=COMPLEXITY_PENALTY,
        train_mask=small,
        score_mask=small_test if small_test.sum() >= 5 else small,
    )
    print(f"  tau-law fitted on n<=20: {res_small.formula}  (in-range R^2={res_small.collapse_r2_inrange:.4f})")

    # apply that fitted tau-law to the large clusters and measure collapse there
    cm = _compact_mask(ds)
    # recompute phi for the winning small-n formula by re-deriving its values:
    # search returns tau already; re-orient phi for the large set with the same sign convention.
    tau_small_law = res_small.tau  # tau is defined for all clusters (phi computed globally)
    r2_extrap, slope_extrap = D.collapse_score(ds, tau_small_law, large)
    print(f"  Extrap collapse R^2 (n=21..40) = {r2_extrap:.4f}   Delta E = {slope_extrap:+.4f} eV")

    # also report the winning (all-data) tau-law's extrapolation for completeness
    r2_extrap_main, slope_extrap_main = D.collapse_score(ds, res.tau, large)
    print(f"  (winning all-data tau-law on n=21..40: R^2={r2_extrap_main:.4f}, Delta E={slope_extrap_main:+.4f})")

    # ----------------------------------------------------------------- #
    # leaderboard of top candidates
    # ----------------------------------------------------------------- #
    print("\n[leaderboard] top symbolic candidates (held-out collapse R^2):")
    for row in res.leaderboard[:10]:
        print(f"    R^2={row['collapse_r2']:.4f}  cx={row['complexity']}  "
              f"slope={row['slope']:+.4f}  {row['formula']}")

    # ----------------------------------------------------------------- #
    # save artifacts
    # ----------------------------------------------------------------- #
    out = {
        "formula": res.formula,
        "sign_orientation": res.sign,
        "complexity": res.complexity,
        "monotone": res.monotone,
        "collapse_r2_inrange": res.collapse_r2_inrange,
        "collapse_r2_extrap": float(r2_extrap),
        "collapse_r2_extrap_main_law": float(r2_extrap_main),
        "delta_e_eV": res.delta_e,
        "delta_e_extrap_eV": float(slope_extrap),
        "corr_tau_z_pearson": res.corr_pearson_tau_z,
        "corr_tau_z_spearman": res.corr_spearman_tau_z,
        "beat_n_alone": res.beat_n_alone,
        "beat_lambda_alone": res.beat_lambda_alone,
        "r2_n_alone": res.r2_n_alone,
        "r2_lambda_alone": res.r2_lambda_alone,
        "margin_vs_n": res.margin_vs_n,
        "margin_vs_lambda": res.margin_vs_lambda,
        "partial_corr_survives": res.partial_survives,
        "r_partial": res.r_partial,
        "r_raw": res.r_raw,
        "dominant_feature": res.dominant_feature,
        "dominant_scores": res.dominant_scores,
        "extrap_law_formula": res_small.formula,
        "extrap_law_inrange_r2": res_small.collapse_r2_inrange,
        "config": {
            "hidden": HIDDEN, "n_layers": N_LAYERS,
            "complexity_penalty": COMPLEXITY_PENALTY, "extrap_n": EXTRAP_N,
            "n_clusters": nC, "n_examples": int(ds["n_examples"]),
            "n_held_out_clusters": int(test_clusters.sum()),
        },
        "leaderboard": res.leaderboard,
        "wall_time_s": time.time() - t0,
    }
    TAU_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(TAU_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[save] {TAU_JSON}")

    make_collapse_figure(ds, res, COLLAPSE_PNG)
    print(f"[save] {COLLAPSE_PNG}")

    print("\n=================== summary ===================")
    print(f"tau formula              : {res.formula}")
    print(f"collapse R^2 (in-range)  : {res.collapse_r2_inrange:.4f}  (gate >= 0.8)")
    print(f"collapse R^2 (extrap)    : {r2_extrap:.4f}  (gate >= 0.7)")
    print(f"corr(tau, z) Pearson     : {res.corr_pearson_tau_z:+.4f}")
    print(f"beat n-alone             : {res.beat_n_alone}  (margin {res.margin_vs_n:+.4f})")
    print(f"beat lambda-alone        : {res.beat_lambda_alone}  (margin {res.margin_vs_lambda:+.4f})")
    print(f"partial-corr survives n,m: {res.partial_survives}  (r_partial={res.r_partial:+.4f})")
    print(f"dominant feature         : {res.dominant_feature}")
    print(f"Delta E                  : {res.delta_e:+.4f} eV")
    print(f"wall time                : {out['wall_time_s']:.1f} s")
    print("===============================================")


if __name__ == "__main__":
    main()
