"""TDS + complementary characterization joint inference: the degeneracy breaker.

What this shows
---------------
A single TDS curve fixes the de-trapping energy of each mode and that mode's total trap
concentration, but not which Vac_nH_m cell carries it: the energy->config map is many-to-one, so
the TDS-only vacancy-size posterior P(n) is broad (~90 candidate (n,m) cells for the low mode,
n-marginal 90% ci roughly [2,15]). This script demonstrates -- on a methodological,
explicitly-synthetic basis -- how complementary characterization collapses that degeneracy:
reweighting the TDS (n,m) posterior by a complementary likelihood (a proper Bayesian update)
narrows P(n) and shrinks the candidate (n,m) set.

Data provenance -- read this
----------------------------
* Real: the TDS posterior. It comes from the real hand-digitized Ma et al. (Acta Mater. 294
  (2025) 121130) Fig.10b deuterium-TDS curve, inverted by the committed ABC posterior over the
  de-trapping-energy spectrum theta_E (scripts.p6_energy_inverse; cached in
  artifacts/p6_energy_fit.npz), then mapped to a Vac_nH_m posterior by
  okmc_reverse.inference.config_posterior (uniform spread of each mode's total concentration over
  its degenerate (n,m) cells -- the unidentified split).
* Synthetic / illustrative: the PAS / NRA / TEM inputs. We have no real PAS / NRA / TEM data for
  these samples. The PAS mean cluster size (n_bar = 6 +/- 2), the NRA trap depth, and the TEM
  size distribution used here are assumed demonstration values, not measurements. This is a
  methodological demonstration of how such data would break the degeneracy, not a measured result.

The two degeneracy routes (do not conflate)
-------------------------------------------
* More TDS data tightens the identifiable de-trapping energies; it does not break the
  energy->config (n,m) degeneracy.
* Complementary characterization (this task) adds info about the unidentifiable (n,m) split
  (cluster size via PAS/TEM, trap depth via NRA) -> it breaks the config degeneracy.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

from okmc_reverse.inference.config_posterior import theta_E_samples_to_config_posterior
from okmc_reverse.inference.joint_inference import (
    pas_likelihood_update, nra_likelihood_update, tem_likelihood_update,
    cell_depth_nm, n_marginal_from_cell_weight, n_marginal_width,
    candidate_set_size, SYNTHETIC_COMPLEMENTARY_NOTE,
)

CACHE = "artifacts/p6_energy_fit.npz"
TOL = 0.03

# --- Synthetic / illustrative complementary inputs (assumed, not measured) ---------------------
PAS_NBAR, PAS_SIGMA = 6.0, 2.0          # assumed PAS mean cluster size n_bar = 6 +/- 2
NRA_DEPTH_NM, NRA_SIGMA_NM = None, 2.0  # depth set below to the small-cluster depth (illustrative)
TEM_MEAN, TEM_WIDTH = 6.0, 2.0          # assumed TEM imaged size distribution (mean 6, width 2)


def _real_abc():
    """The real Fig.10b ABC theta_E posterior (cached from scripts.p6_energy_inverse).

    Reuses artifacts/p6_energy_fit.npz (the committed real-data ABC posterior: E_low 1.57
    [1.49,1.70], E_high 1.97 [1.87,2.08] eV). Falls back to re-running the real ABC inversion if
    the cache is absent (slow: ~minutes). The TDS posterior is real; only the complementary inputs
    below are synthetic.
    """
    if os.path.exists(CACHE):
        return np.load(CACHE)["abc"]
    from scripts.p6_energy_inverse import real_obs, _load_warp_or_none, abc_posterior
    warp = _load_warp_or_none()
    obs_n = real_obs() / max(real_obs().max(), 1e-12)
    return abc_posterior(obs_n, warp, n_draws=3000, accept_frac=0.02, seed=0)


def _summary(cell_weight, label):
    nv, p = n_marginal_from_cell_weight(cell_weight)
    from okmc_reverse.inference.joint_inference import _weighted_credible_interval
    lo, hi = _weighted_credible_interval(nv, p, cred=0.90) if nv.size else (float("nan"),) * 2
    mean = float(np.sum(nv * p)) if nv.size else float("nan")
    width = n_marginal_width(cell_weight, cred=0.90)
    nset = candidate_set_size(cell_weight, thresh=1e-3)
    print(f"  {label:14s}: n_mean {mean:4.1f}, 90% CI [{lo:.0f},{hi:.0f}] (width {width:.0f}), "
          f"{nset} candidate (n,m) cells (>0.1% mass)")
    return dict(nv=nv, p=p, lo=lo, hi=hi, mean=mean, width=width, nset=nset)


def main():
    os.makedirs("artifacts", exist_ok=True)
    global NRA_DEPTH_NM
    print("TDS + complementary characterization joint inference (degeneracy breaker)")
    print(SYNTHETIC_COMPLEMENTARY_NOTE)
    print()

    # --- Real: the TDS-only Vac_nH_m posterior from the real Fig.10b ABC theta_E posterior ------
    abc = _real_abc()
    tds = theta_E_samples_to_config_posterior(abc, tol=TOL)
    cw_tds = tds["cell_weight"]
    print(f"Real TDS posterior (from Ma Fig.10b ABC theta_E, {abc.shape[0]} draws): "
          f"E_low mode -> {len(tds['per_mode_candidates'][0])} cells, "
          f"E_high mode -> {len(tds['per_mode_candidates'][1])} cells")

    # --- Synthetic complementary updates (proper Bayesian reweights) ----------------------------
    NRA_DEPTH_NM = cell_depth_nm(4, 4)   # illustrative: NRA depth consistent with a small cluster
    cw_pas = pas_likelihood_update(cw_tds, n_bar_obs=PAS_NBAR, sigma=PAS_SIGMA)
    cw_pas_nra = nra_likelihood_update(cw_pas, depth_obs_nm=NRA_DEPTH_NM, sigma_nm=NRA_SIGMA_NM)
    cw_tem = tem_likelihood_update(cw_tds, n_mean_obs=TEM_MEAN, n_width_obs=TEM_WIDTH)

    print("\ndegeneracy reduction (vacancy-size marginal P(n)):")
    s_tds = _summary(cw_tds, "TDS only")
    s_pas = _summary(cw_pas, f"TDS+PAS")
    s_pasnra = _summary(cw_pas_nra, "TDS+PAS+NRA")
    s_tem = _summary(cw_tem, "TDS+TEM")

    d_pas = s_tds["width"] - s_pas["width"]
    d_pasnra = s_tds["width"] - s_pasnra["width"]
    print(f"\n  PAS narrows the n-marginal 90% ci width by {d_pas:.0f} sizes "
          f"({s_tds['width']:.0f} -> {s_pas['width']:.0f}); "
          f"+NRA by {d_pasnra:.0f} ({s_tds['width']:.0f} -> {s_pasnra['width']:.0f}).")
    print(f"  candidate (n,m) cells (>0.1% mass): TDS {s_tds['nset']} -> TDS+PAS {s_pas['nset']} "
          f"-> TDS+PAS+NRA {s_pasnra['nset']}.")
    print("  (PAS n_bar, NRA depth, TEM dist are synthetic illustrative inputs -- not measured.)")

    # --- figure: n-marginal TDS vs TDS+PAS vs TDS+PAS+NRA + the (n,m) candidate set shrinking ---
    fig = plt.figure(figsize=(13.5, 4.8))

    ax1 = fig.add_subplot(1, 2, 1)
    for s, c, lab in [(s_tds, "0.6", f"TDS only (ci width {s_tds['width']:.0f})"),
                      (s_pas, "C0", f"TDS+PAS (ci width {s_pas['width']:.0f})"),
                      (s_pasnra, "C3", f"TDS+PAS+NRA (ci width {s_pasnra['width']:.0f})")]:
        ax1.plot(s["nv"], s["p"], "-o", color=c, ms=3.5, lw=1.8, label=lab)
    ax1.axvline(PAS_NBAR, ls=":", c="k", lw=1.0)
    ax1.text(PAS_NBAR, ax1.get_ylim()[1] * 0.96, " Synthetic PAS\n n_bar=6+-2", fontsize=7,
             va="top", ha="left")
    ax1.set_xlabel("vacancy size n  (Vac_nH_m)")
    ax1.set_ylabel("posterior P(n)")
    ax1.set_title("vacancy-size posterior collapses\nas complementary data is added")
    ax1.legend(fontsize=8)
    ax1.text(0.98, 0.60,
             "TDS posterior = real (Ma Fig.10b).\nPAS / NRA values = synthetic\nillustrative "
             "inputs, not measured.",
             transform=ax1.transAxes, fontsize=6.8, va="top", ha="right",
             bbox=dict(boxstyle="round", fc="0.96", ec="0.7"))

    ax2 = fig.add_subplot(1, 2, 2)
    stages = ["TDS\nonly", "TDS+PAS", "TDS+PAS\n+NRA"]
    nsets = [s_tds["nset"], s_pas["nset"], s_pasnra["nset"]]
    bars = ax2.bar(stages, nsets, color=["0.6", "C0", "C3"], alpha=0.85)
    for b, v in zip(bars, nsets):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.5, str(v), ha="center", fontsize=10)
    ax2.set_ylabel("# candidate (n,m) cells (>0.1% mass)")
    ax2.set_title("energy->config degeneracy collapses\n(candidate (n,m) set shrinks)")
    ax2.text(0.5, -0.22,
             "Synthetic / illustrative complementary inputs (PAS/NRA), real TDS posterior.",
             transform=ax2.transAxes, fontsize=7, ha="center", color="0.3")

    fig.tight_layout()
    out = "artifacts/p6_degeneracy_breaking.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nplot -> {out}")

    # cache the headline degeneracy-reduction numbers (the .png is gitignored; the .npz is the
    # committed authoritative artifact). All complementary inputs synthetic.
    npz = "artifacts/p6_degeneracy_breaking.npz"
    np.savez(npz,
             tds_width=s_tds["width"], pas_width=s_pas["width"], pasnra_width=s_pasnra["width"],
             tds_ci=np.array([s_tds["lo"], s_tds["hi"]]),
             pas_ci=np.array([s_pas["lo"], s_pas["hi"]]),
             pasnra_ci=np.array([s_pasnra["lo"], s_pasnra["hi"]]),
             tds_nset=s_tds["nset"], pas_nset=s_pas["nset"], pasnra_nset=s_pasnra["nset"],
             pas_nbar=PAS_NBAR, pas_sigma=PAS_SIGMA, nra_depth=NRA_DEPTH_NM,
             nra_sigma=NRA_SIGMA_NM, n_abc=int(abc.shape[0]),
             note="Synthetic PAS/NRA/TEM inputs; real TDS posterior (Ma Fig.10b ABC).")
    print(f"cache -> {npz}")

    return dict(tds=s_tds, pas=s_pas, pas_nra=s_pasnra, tem=s_tem,
                pas_nbar=PAS_NBAR, pas_sigma=PAS_SIGMA, nra_depth=NRA_DEPTH_NM,
                nra_sigma=NRA_SIGMA_NM, n_abc=int(abc.shape[0]))


if __name__ == "__main__":
    main()
