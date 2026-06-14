# okmc_reverse/inference/joint_inference.py
"""Multi-condition joint inversion of the real Ma Fig.10(a-d) pre-damage series.

Data provenance: real. The four curves this fits are the real hand-digitized (~10%) Ma et al.
(Acta Mater. 294 (2025) 121130) Fig.10(a-d) deuterium-TDS Experiment traces (300/450/600/800 K
pre-damage, all at the same 3 K/min oven ramp), i.e. scripts.p6_multicurve_validation.REAL_CURVES.
This is the same real data used elsewhere in this work -- not synthetic, not illustrative.

The physical hypothesis we test (we do not assume it)
-----------------------------------------------------
Across the four pre-damage temperatures the de-trapping energies are the same (the defect types --
monovacancies + vacancy clusters -- do not change) and only the trap populations shift: as the
pre-damage temperature rises, monovacancies anneal / cluster, so the low-energy (monovacancy)
mode loses relative weight to the deeper cluster mode.

The joint model
---------------
We re-use the continuous-energy forward (energy_spectrum.energy_tds) but tie its energy/width
parameters across the four curves and free only the per-curve populations:

    Shared across all conditions : E_low, w_low, E_high, w_high          (4 params)
    per-condition (one per curve): log_c_low_i, log_c_high_i, depth_i    (3 * n_cond params)

The fit minimises the stacked active-window residuals of the shape-normalised energy_tds at each
condition (each curve normalised to its own peak, since only shape is trustworthy -- absolute
concentration is not; see the data provenance). The shared (E_low, E_high) is therefore the
de-trapping energy that simultaneously explains all four curves.

What joint fitting does and does not buy (the two degeneracy routes -- stated)
------------------------------------------------------------------------------
- More TDS (this multi-condition joint fit) tightens the identifiable de-trapping energies:
  forcing one shared energy to fit four curves shrinks its uncertainty below the spread of four
  independent single-curve fits. We quantify this (E_low_ci / E_high_ci from the Gauss-Newton
  J^T J at the optimum) and compare to the independent spread.
- It does not by itself break the energy->config (n,m) degeneracy: a shared energy still maps to
  many (n,m) cells. Breaking that requires complementary characterization. The
  per-condition weights we extract are the population trend, not a config identification.

If the hoped-for population trend (low-mode weight decreasing with pre-damage T) does not show up
in the real data, low_mode_weight_trend reports the null -- we never rig the sign.
"""
from __future__ import annotations

import numpy as np

from ..config.energy_spectrum import THETA_E_BOUNDS, energy_tds

# free-parameter layout ------------------------------------------------------------------------
# shared block (in this order), then per-condition blocks [log_c_low, log_c_high, depth_nm].
_SHARED_NAMES = ["E_low", "w_low", "E_high", "w_high"]
_PERCOND_NAMES = ["log_c_low", "log_c_high", "depth_nm"]


def _active_mask(centers, lo=450.0, hi=900.0):
    c = np.asarray(centers, float)
    return (c >= lo) & (c <= hi)


def _bounds_vectors(n_cond):
    """(lo, hi) bound vectors for the packed [shared | per-cond blocks] parameter vector."""
    lo = [THETA_E_BOUNDS[n][0] for n in _SHARED_NAMES]
    hi = [THETA_E_BOUNDS[n][1] for n in _SHARED_NAMES]
    for _ in range(n_cond):
        for n in _PERCOND_NAMES:
            lo.append(THETA_E_BOUNDS[n][0])
            hi.append(THETA_E_BOUNDS[n][1])
    return np.array(lo, float), np.array(hi, float)


def _unpack(theta, n_cond):
    """Packed vector -> (shared dict, list of per-condition dicts)."""
    shared = dict(zip(_SHARED_NAMES, theta[:4]))
    per = []
    off = 4
    for _ in range(n_cond):
        per.append(dict(zip(_PERCOND_NAMES, theta[off:off + 3])))
        off += 3
    return shared, per


def _theta_E_for_condition(shared, pc):
    """Assemble a full 7-D theta_E (THETA_E_NAMES order) from shared + per-condition params."""
    return np.array([
        shared["E_low"], shared["w_low"], pc["log_c_low"],
        shared["E_high"], shared["w_high"], pc["log_c_high"], pc["depth_nm"],
    ], float)


def _forward_norm(theta_E, warp, beta, edges, cd_n_points):
    from ..config.energy_spectrum import energy_tds as _etds  # local alias keeps top import used
    _, r = _etds(theta_E, beta=beta, T_edges=edges, cd_n_points=cd_n_points, warp=warp)
    m = r.max()
    return r / m if m > 0 else r


def _obs_on_centers(T, r, centers):
    o = np.interp(centers, np.asarray(T, float), np.asarray(r, float), left=0.0, right=0.0)
    return o / max(o.max(), 1e-12)


def _active_r2(pred, obs, mask):
    p = pred[mask] / max(pred.max(), 1e-12)
    o = obs[mask] / max(obs.max(), 1e-12)
    ss_res = float(np.sum((p - o) ** 2))
    ss_tot = float(np.sum((o - o.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def joint_multicondition_fit(curves_by_condition, warp, *, beta=3.0 / 60.0,
                             edges=None, cd_n_points=12, n_starts=4, max_nfev=60, seed=0):
    """Joint least-squares fit of shared de-trapping energies + per-condition populations.

    Real data. ``curves_by_condition`` is a dict {condition_T(K): (T_array, rate_array)} -- the
    real Ma Fig.10(a-d) pre-damage curves (scripts.p6_multicurve_validation.REAL_CURVES). All
    curves share the same (E_low, w_low, E_high, w_high); each gets its own (log_c_low,
    log_c_high, depth_nm). The objective is the stacked active-window (450-900 K) residual of the
    shape-normalised energy_tds at every condition.

    Parameters
    ----------
    warp : the fitted CD<->OKMC temperature warp (or None) -- passed straight to energy_tds.
    beta, edges, cd_n_points : forward settings (edges defaults to the P6 300..1000 K, 12 K grid).
    n_starts : multi-start count (start 0 is the grid-scan optimum; the rest are prior draws) to
        guard the narrow good-fit corner against local minima.
    max_nfev : per-start least_squares budget (bounds runtime: each nfev is n_cond forwards).

    Returns
    -------
    dict with (arrays aligned with ``conditions``, the sorted condition list):
      ``conditions``                     -- sorted condition temperatures (K);
      ``E_low`` / ``E_high`` (float)     -- the shared de-trapping energies (eV, identifiable);
      ``w_low`` / ``w_high`` (float)     -- shared Gaussian widths (eV);
      ``E_low_ci`` / ``E_high_ci``       -- (lo,hi) Gauss-Newton 1-sigma-ish ci on each shared E
                                            (from J^T J at the optimum; the tightening metric);
      ``log_c_low`` / ``log_c_high`` / ``depth_nm`` -- per-condition arrays;
      ``low_weight`` / ``high_weight``   -- per-condition mode concentrations (10**log_c);
      ``low_weight_frac``                -- per-condition low/(low+high) weight fraction;
      ``active_r2``                      -- per-condition active-window R2 (the fit-quality check);
      ``curves`` (n_cond, n_centers)     -- per-condition shape-normalised fitted curves;
      ``obs`` (n_cond, n_centers)        -- per-condition normalised real curves (on ``centers``);
      ``centers``                        -- the bin centers the curves live on;
      ``theta`` (array)                  -- the packed optimum (shared | per-cond blocks);
      ``cost``                           -- the final stacked-residual 0.5*||r||^2.
    """
    from scipy.optimize import least_squares
    from ..config.energy_spectrum import sample_prior_E

    if edges is None:
        edges = np.arange(300.0, 1001.0, 12.0)
    edges = np.asarray(edges, float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mask = _active_mask(centers)

    conds = sorted(curves_by_condition)
    n_cond = len(conds)
    obs = np.array([_obs_on_centers(*curves_by_condition[c], centers) for c in conds])

    lo, hi = _bounds_vectors(n_cond)

    def residuals(theta):
        shared, per = _unpack(theta, n_cond)
        chunks = []
        for ci in range(n_cond):
            th_E = _theta_E_for_condition(shared, per[ci])
            pred = _forward_norm(th_E, warp, beta, edges, cd_n_points)
            chunks.append((pred - obs[ci])[mask])
        return np.concatenate(chunks)

    # --- multi-start initialisation: grid-scan optimum (start 0) + prior draws -------------------
    rng = np.random.default_rng(seed)
    grid_shared = np.array([1.60, 0.07, 2.00, 0.07])          # E_low, w_low, E_high, w_high
    grid_pc = np.array([-5.5, -5.5, 800.0])                    # log_c_low, log_c_high, depth_nm
    x0_grid = np.concatenate([grid_shared] + [grid_pc.copy() for _ in range(n_cond)])
    inits = [np.clip(x0_grid, lo, hi)]
    for _ in range(max(0, n_starts - 1)):
        pe = sample_prior_E(rng)   # one 7-D prior draw -> seed shared + every per-cond block
        sh = np.array([pe[0], pe[1], pe[3], pe[4]])
        x0 = np.concatenate([sh] + [np.array([pe[2], pe[5], pe[6]]) for _ in range(n_cond)])
        inits.append(np.clip(x0, lo, hi))

    best = None
    for x0 in inits:
        try:
            sol = least_squares(residuals, x0, bounds=(lo, hi),
                                max_nfev=max_nfev, method="trf")
        except Exception:
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        raise RuntimeError("joint_multicondition_fit: all starts failed")

    theta = best.x
    shared, per = _unpack(theta, n_cond)

    # per-condition curves + active-R2 ----------------------------------------------------------
    curves = np.zeros((n_cond, centers.size))
    r2 = np.zeros(n_cond)
    for ci in range(n_cond):
        th_E = _theta_E_for_condition(shared, per[ci])
        c = _forward_norm(th_E, warp, beta, edges, cd_n_points)
        curves[ci] = c
        r2[ci] = _active_r2(c, obs[ci], mask)

    log_c_low = np.array([per[ci]["log_c_low"] for ci in range(n_cond)])
    log_c_high = np.array([per[ci]["log_c_high"] for ci in range(n_cond)])
    depth_nm = np.array([per[ci]["depth_nm"] for ci in range(n_cond)])
    low_w = 10.0 ** log_c_low
    high_w = 10.0 ** log_c_high
    low_frac = low_w / (low_w + high_w)

    e_low_ci, e_high_ci = _shared_energy_ci(residuals, theta, lo, hi)

    return {
        "conditions": np.array(conds),
        "E_low": float(shared["E_low"]), "E_high": float(shared["E_high"]),
        "w_low": float(shared["w_low"]), "w_high": float(shared["w_high"]),
        "E_low_ci": e_low_ci, "E_high_ci": e_high_ci,
        "log_c_low": log_c_low, "log_c_high": log_c_high, "depth_nm": depth_nm,
        "low_weight": low_w, "high_weight": high_w, "low_weight_frac": low_frac,
        "active_r2": r2,
        "curves": curves, "obs": obs, "centers": centers,
        "theta": theta, "cost": float(best.cost),
    }


def _shared_energy_ci(residuals, theta, lo, hi, idx_low=0, idx_high=2):
    """Gauss-Newton ci for the two shared energies from J^T J at the optimum.

    The shared energies are columns 0 (E_low) and 2 (E_high) of the packed vector. We build the
    finite-difference Jacobian of the stacked residual, estimate the noise variance sigma^2 =
    2*cost / (n_res - n_par), and take the parameter covariance sigma^2 (J^T J)^{-1}; the ci is
    the point estimate +/- z*sqrt(diag) with z = 1.645 for a 90% Gaussian interval (matching the
    "90%" the scripts/manuscript report -- the earlier 1.96 was a ~95% interval mislabelled 90%).
    This is the standard least-squares uncertainty -- it shrinks precisely because four curves
    constrain one energy
    (the tightening we quantify). Clamped to bounds; if J^T J is singular we
    fall back to a small symmetric interval so the caller still gets a finite ci.
    """
    theta = np.asarray(theta, float)
    r0 = residuals(theta)
    n_res, n_par = r0.size, theta.size
    eps = 1e-3
    J = np.zeros((n_res, n_par))
    for j in range(n_par):
        step = eps * max(abs(theta[j]), 1.0)
        tp = theta.copy(); tp[j] = min(tp[j] + step, hi[j])
        tm = theta.copy(); tm[j] = max(tm[j] - step, lo[j])
        denom = tp[j] - tm[j]
        if denom <= 0:
            continue
        J[:, j] = (residuals(tp) - residuals(tm)) / denom
    cost = 0.5 * float(np.dot(r0, r0))
    dof = max(n_res - n_par, 1)
    sigma2 = 2.0 * cost / dof
    try:
        cov = sigma2 * np.linalg.inv(J.T @ J)
        se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        se = np.full(n_par, 0.02)

    def ci(i, name):
        half = 1.645 * float(se[i])             # z for a 90% Gaussian interval (was 1.96 = ~95%)
        if not np.isfinite(half) or half <= 0:
            half = 0.02
        c = float(theta[i])
        return (max(c - half, THETA_E_BOUNDS[name][0]),
                min(c + half, THETA_E_BOUNDS[name][1]))

    return ci(idx_low, "E_low"), ci(idx_high, "E_high")


def low_mode_weight_trend(joint_result) -> dict:
    """Extract the low-mode (monovacancy) population trend vs pre-damage T from a joint-fit result.

    Returns the per-condition low-mode weight fraction (low/(low+high)), its first/last endpoints
    (300 K vs 800 K), and the Spearman rank correlation of the fraction with pre-damage T. The
    physical prediction is a decrease (monovacancies anneal as pre-damage T rises) -> negative
    Spearman and frac_first > frac_last.: this only reports the measured trend -- the
    caller asserts the sign; if the data do not show it, the null is visible here, not hidden.
    """
    conds = np.asarray(joint_result["conditions"], float)
    frac = np.asarray(joint_result["low_weight_frac"], float)
    return {
        "conditions": conds,
        "low_weight_frac": frac,
        "frac_first": float(frac[0]),
        "frac_last": float(frac[-1]),
        "spearman": _spearman(conds, frac),
    }


def _spearman(x, y):
    """Spearman rank correlation (no scipy.stats dependency; ties -> average ranks)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    if x.size < 2:
        return float("nan")
    rx, ry = _rankdata(x), _rankdata(y)
    rx = rx - rx.mean(); ry = ry - ry.mean()
    denom = np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2))
    return float(np.sum(rx * ry) / denom) if denom > 0 else float("nan")


def _rankdata(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, float)
    ranks[order] = np.arange(1, a.size + 1, dtype=float)
    # average ties
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(counts.size); np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]


# ==================================================================================================
# TDS + complementary characterization joint inference (the degeneracy breaker).
#
# Data provenance: the TDS posterior these functions reweight is real (it derives
# from the real Ma Fig.10b ABC theta_E samples via config_posterior). But the complementary
# inputs -- the PAS mean cluster size, the NRA trap depth, the TEM size distribution -- are
# synthetic / illustrative assumed values. We have no real PAS / NRA / TEM measurements for these
# samples. Everything below is an explicitly synthetic methodological demonstration of how
# multi-modal data collapses the energy->config degeneracy. The chosen numbers (PAS n_bar = 6
# +/- 2, etc.) are assumed for illustration, not measured.
#
# The two degeneracy routes:
#   - More TDS data tightens the identifiable de-trapping energies. It does not by itself
#     break the energy->config (n,m) degeneracy: one energy still maps to many (n,m) cells.
#   - Complementary characterization (this module) adds information about the unidentifiable (n,m)
#     split -- cluster size (PAS, TEM) and trap depth (NRA) -- so it is what breaks the config
#     degeneracy. We reweight the TDS (n,m) posterior by each complementary likelihood (a proper
#     Bayesian update): mass-conserving, normalisable, touching only tabulated cells.
# ==================================================================================================

#: Plain-language synthetic-data banner (re-used in the driver + figure captions).
SYNTHETIC_COMPLEMENTARY_NOTE = (
    "Synthetic / illustrative: the PAS / NRA / TEM values are assumed demonstration inputs, not "
    "real measurements. We have no real PAS / NRA / TEM data for these samples. This is a "
    "methodological demonstration of how complementary characterization breaks the energy->config "
    "degeneracy."
)

# --- an explicitly synthetic illustrative depth model depth(n) for the NRA update ---------------
# Real NRA depth profiles depend on the implantation / damage profile, not on cluster size in any
# universal way; this monotone depth(n) is a deliberately simple illustrative stand-in so the NRA
# update has a cell-dependent observable to act on. It is synthetic and must be labelled as such.
_DEPTH_BASE_NM = 2.0        # assumed near-surface depth of the smallest cluster (illustrative)
_DEPTH_PER_N_NM = 0.5       # assumed extra depth per vacancy in the cluster (illustrative)


def cell_depth_nm(n: int, m: int) -> float:
    """Synthetic illustrative trap-depth (nm) of a Vac_nH_m cell for the NRA demonstration.

    Not physical: an assumed monotone depth(n) = base + slope*n (larger clusters sit deeper),
    used only so the synthetic NRA update has a cell-dependent observable. There is no real NRA
    depth-per-cell data; this is an illustrative stand-in (see SYNTHETIC_COMPLEMENTARY_NOTE).
    """
    return float(_DEPTH_BASE_NM + _DEPTH_PER_N_NM * float(n))


def _gaussian(x, mu, sigma):
    """Unnormalised Gaussian kernel exp(-0.5*((x-mu)/sigma)^2) (the likelihood shape)."""
    s = max(float(sigma), 1e-9)
    z = (np.asarray(x, float) - float(mu)) / s
    return np.exp(-0.5 * z * z)


def _reweight(cell_weight: dict, like_fn) -> dict:
    """Multiply each cell's TDS weight by a per-cell likelihood, then renormalise to the same total.

    A proper Bayesian update on a discrete support: posterior_cell propto prior_cell * like_cell.
    We renormalise so the total posterior mass equals the input total (mass-conserving -- a
    likelihood reweight redistributes probability, it does not create or destroy it). Touches only
    the tabulated cells already in ``cell_weight`` (never fabricates a config). Cells whose
    likelihood is ~0 drop out (their mass flows to the surviving, more-consistent cells), which is
    exactly the degeneracy collapse.
    """
    keys = list(cell_weight)
    prior = np.array([cell_weight[k] for k in keys], float)
    total = prior.sum()
    like = np.array([like_fn(n, m) for (n, m) in keys], float)
    post = prior * like
    s = post.sum()
    if s <= 0:                     # likelihood killed all mass -> keep prior (: no info gained)
        return {k: float(w) for k, w in zip(keys, prior)}
    post = post / s * total        # renormalise to the original total (mass conservation)
    return {k: float(w) for k, w in zip(keys, post) if w > 0.0}


def pas_likelihood_update(cell_weight: dict, *, n_bar_obs: float, sigma: float) -> dict:
    """Reweight the TDS (n,m) posterior by a synthetic PAS observation of mean cluster size n_bar.

    Synthetic / illustrative (see SYNTHETIC_COMPLEMENTARY_NOTE): ``n_bar_obs`` (e.g. 6) +/-
    ``sigma`` (e.g. 2) is an assumed positron-annihilation-spectroscopy reading -- positron
    lifetime grows with open-volume / vacancy-cluster size, so PAS informs the cluster size n. We
    model the likelihood as Gaussian in the cell's vacancy size n:
        L(n,m) = exp(-0.5*((n - n_bar_obs)/sigma)^2).
    This is a proper reweight: only tabulated cells, normalisable, mass-conserving. It adds info
    about the unidentifiable (n,m) split (the cluster size), so it breaks the energy->config
    degeneracy that TDS alone leaves open.
    """
    return _reweight(cell_weight, lambda n, m: float(_gaussian(n, n_bar_obs, sigma)))


def nra_likelihood_update(cell_weight: dict, *, depth_obs_nm: float, sigma_nm: float) -> dict:
    """Reweight the TDS (n,m) posterior by a synthetic NRA observation of trap depth (nm).

    Synthetic / illustrative (see SYNTHETIC_COMPLEMENTARY_NOTE): ``depth_obs_nm`` +/- ``sigma_nm``
    is an assumed nuclear-reaction-analysis depth reading. NRA constrains where the traps sit
    (depth), a different non-identifiable axis from size. Using the explicitly synthetic
    ``cell_depth_nm(n,m)`` illustrative depth model, the likelihood is Gaussian in depth:
        L(n,m) = exp(-0.5*((cell_depth_nm(n,m) - depth_obs_nm)/sigma_nm)^2).
    Proper reweight (only tabulated cells, normalisable, mass-conserving).
    """
    return _reweight(
        cell_weight,
        lambda n, m: float(_gaussian(cell_depth_nm(n, m), depth_obs_nm, sigma_nm)),
    )


def tem_likelihood_update(cell_weight: dict, *, n_mean_obs: float, n_width_obs: float) -> dict:
    """Reweight the TDS (n,m) posterior by a synthetic TEM observation of the size distribution.

    Synthetic / illustrative (see SYNTHETIC_COMPLEMENTARY_NOTE): TEM images the cluster-size
    distribution; we summarise an assumed measured distribution as a Gaussian over vacancy size n
    with mean ``n_mean_obs`` and width ``n_width_obs`` and use it as the per-cell likelihood:
        L(n,m) = exp(-0.5*((n - n_mean_obs)/n_width_obs)^2).
    Same Gaussian-in-n form as PAS but representing the imaged size distribution rather than the
    mean-size scalar. Proper reweight (only tabulated cells, normalisable, mass-conserving).
    """
    return _reweight(cell_weight, lambda n, m: float(_gaussian(n, n_mean_obs, n_width_obs)))


# --- helpers to read off the degeneracy-reduction metrics from a (reweighted) cell_weight ------

def n_marginal_from_cell_weight(cell_weight: dict):
    """(n_values, P(n)) marginal over vacancy size n from a (reweighted) (n,m)->weight dict.

    Sums each cell's weight onto its vacancy size n and normalises. Returns (sorted n_values
    array, normalised P(n) array). Empty -> (empty, empty).
    """
    size_w = {}
    for (n, _m), w in cell_weight.items():
        size_w[n] = size_w.get(n, 0.0) + float(w)
    if not size_w:
        return np.array([], int), np.array([], float)
    n_values = np.array(sorted(size_w), int)
    p = np.array([size_w[n] for n in n_values], float)
    s = p.sum()
    return n_values, (p / s if s > 0 else p)


def n_marginal_width(cell_weight: dict, *, cred: float = 0.90) -> float:
    """Width (n_hi - n_lo) of the central ``cred`` credible interval of the n-marginal.

    The headline degeneracy-reduction metric: TDS-only vs TDS+PAS(+NRA). Returns 0.0 for an
    empty / single-size marginal.
    """
    n_values, p = n_marginal_from_cell_weight(cell_weight)
    if n_values.size == 0:
        return 0.0
    lo, hi = _weighted_credible_interval(n_values, p, cred=cred)
    return float(hi - lo)


def _weighted_credible_interval(values, weights, cred: float = 0.90):
    """Central ``cred`` credible interval (lo,hi) of a discrete weighted distribution over values."""
    v = np.asarray(values, float)
    w = np.asarray(weights, float)
    order = np.argsort(v)
    v, w = v[order], w[order]
    cdf = np.cumsum(w)
    qlo, qhi = 0.5 * (1.0 - cred), 0.5 * (1.0 + cred)
    lo = v[int(np.searchsorted(cdf, qlo, side="left"))]
    hi = v[min(int(np.searchsorted(cdf, qhi, side="left")), len(v) - 1)]
    return float(lo), float(hi)


def candidate_set_size(cell_weight: dict, *, thresh: float = 0.0) -> int:
    """Number of candidate (n,m) cells carrying more than ``thresh`` fraction of the total weight.

    With thresh=0 this is the raw support size. A positive thresh (e.g. 1e-3) counts only cells
    that retain non-negligible posterior mass -- the right way to show the candidate set shrinking
    after a complementary update (cells whose likelihood is tiny but nonzero stop counting).
    """
    total = sum(cell_weight.values())
    if total <= 0:
        return 0
    return int(sum(1 for w in cell_weight.values() if (w / total) > thresh))
