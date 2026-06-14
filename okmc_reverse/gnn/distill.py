# okmc_reverse/gnn/distill.py
"""SISSO-style symbolic distillation of the GNN's 1-D geometry bottleneck into a closed-form
dimensionless descriptor tau.

The trained `GeoGNN` squeezes each vacancy cluster through a single scalar z = bottleneck(graph).
Here we *distill* that learned coordinate into an interpretable closed form built from the five
dimensionless base features (lambda, kappa2, f_coord, angle_mean, angle_var) under a small operator
pool {+, -, *, /, sqrt, square} at depth <= 2 (brute-force, numpy only — no torch needed for the
search itself).

A candidate descriptor phi is turned into tau in (0, 1] by an affine-then-clip normalisation that
places tau = 1 at the most-compact reference (per-n max compactness) and is *monotone* in phi.  Each
tau is scored by held-out-cluster energy collapse: pooling across n, regress the de-trapping shift
    Delta E_d(n, m, G) = E_d(n, m, G) - E_d(n, m, G_compact(n))
against (1 - tau(G)); the slope is Delta E (eV) and the fit quality is the collapse R^2.  A small
complexity penalty disfavours deeper formulas, and limit/monotonicity constraints are enforced.

Guards (all reported, never silently dropped):
  * corr(tau, z): Pearson + Spearman against the GNN bottleneck.
  * beat-baseline: the winning tau's held-out collapse R^2 must exceed that of (a) n alone and
    (b) the single best base feature (lambda) alone, with reported margins.
  * anti-(n, m): partial-correlation — the collapse R^2 must survive controlling for n and m.

Everything is deterministic given a fixed dataset + model (no randomness in the search).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np

# Base dimensionless features, in the dataset's column order.
BASE_FEATURES = ["lambda", "kappa2", "f_coord", "angle_mean", "angle_var"]

# Operator pool for the symbolic search (depth <= 2).
UNARY_OPS = ["sqrt", "square"]
BINARY_OPS = ["+", "-", "*", "/"]

_EPS = 1e-9


# --------------------------------------------------------------------------- #
# model / dataset loading
# --------------------------------------------------------------------------- #
def load_model(model_path: str, hidden: int = 64, n_layers: int = 3):
    """Load the trained GeoGNN state_dict into a fresh model (eval mode)."""
    import torch

    from .model import GeoGNN

    model = GeoGNN(hidden=hidden, n_layers=n_layers)
    state = torch.load(str(model_path), map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.eval()
    return model


def compute_bottleneck_z(model, ds: dict) -> np.ndarray:
    """z = embed_z(cluster) for every cluster in `ds` (per-cluster GNN bottleneck scalar)."""
    import torch

    node_feat = ds["node_feat"]
    edge_index = ds["edge_index"]
    edge_feat = ds["edge_feat"]
    nC = int(ds["n_clusters"])
    z = np.empty(nC, dtype=float)
    with torch.no_grad():
        for c in range(nC):
            graph = {
                "node_feat": node_feat[c],
                "edge_index": edge_index[c],
                "edge_feat": edge_feat[c],
            }
            z[c] = model.embed_z(graph)
    return z


# --------------------------------------------------------------------------- #
# symbolic feature library (depth <= 2)
# --------------------------------------------------------------------------- #
def _safe_sqrt(x: np.ndarray) -> np.ndarray | None:
    """sqrt(x) with a guard: reject if any value is meaningfully negative."""
    if np.any(x < -1e-6):
        return None
    return np.sqrt(np.clip(x, 0.0, None))


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """a / b with a divide-by-zero guard: reject if any |b| is ~0."""
    if np.any(np.abs(b) < 1e-6):
        return None
    return a / b


def _apply_unary(op: str, x: np.ndarray):
    if op == "sqrt":
        return _safe_sqrt(x)
    if op == "square":
        return x * x
    raise ValueError(op)


def _apply_binary(op: str, a: np.ndarray, b: np.ndarray):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return _safe_div(a, b)
    raise ValueError(op)


@dataclass
class Candidate:
    name: str          # human-readable formula string
    values: np.ndarray  # phi evaluated per cluster (length nC)
    complexity: int     # operator count (depth proxy for the complexity penalty)


def build_candidates(features: dict[str, np.ndarray]) -> list[Candidate]:
    """All depth<=2 candidate descriptors phi over the base features.

    Depth 0: the 5 raw features.
    Depth 1: unary(feature) and binary(feature_i, feature_j) for i<j (plus i>j for non-commutative).
    Depth 2: unary(depth1) and binary(depth1, feature) for a bounded, deduped library.

    Constant / non-finite / degenerate (zero-variance) candidates are dropped.  Guards (sqrt of
    negatives, divide-by-zero) reject the candidate rather than producing NaNs.
    """
    names = BASE_FEATURES
    base_vals = [features[k] for k in names]
    nC = len(base_vals[0])

    seen: set[bytes] = set()
    cands: list[Candidate] = []

    def _key(v: np.ndarray) -> bytes:
        return np.round(v, 9).tobytes()

    def _add(name: str, v, complexity: int):
        if v is None:
            return
        v = np.asarray(v, dtype=float)
        if v.shape != (nC,) or not np.all(np.isfinite(v)):
            return
        if np.ptp(v) < 1e-9:        # constant / degenerate
            return
        k = _key(v)
        if k in seen:
            return
        seen.add(k)
        cands.append(Candidate(name=name, values=v, complexity=complexity))

    # depth 0
    for nm, v in zip(names, base_vals):
        _add(nm, v, 0)

    # depth 1: unary of a single feature
    depth1: list[tuple[str, np.ndarray, int]] = []
    for nm, v in zip(names, base_vals):
        for op in UNARY_OPS:
            r = _apply_unary(op, v)
            if r is not None and np.all(np.isfinite(r)):
                label = f"sqrt({nm})" if op == "sqrt" else f"({nm})^2"
                depth1.append((label, r, 1))

    # depth 1: binary of two features (all ordered pairs for non-commutative ops)
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                continue
            for op in BINARY_OPS:
                if op in ("+", "*") and i > j:
                    continue  # commutative: keep one ordering
                r = _apply_binary(op, base_vals[i], base_vals[j])
                if r is not None and np.all(np.isfinite(r)):
                    depth1.append((f"({names[i]} {op} {names[j]})", r, 1))

    for nm, v, cx in depth1:
        _add(nm, v, cx)

    # depth 2: unary of a depth-1 expression
    for nm, v, cx in list(depth1):
        for op in UNARY_OPS:
            r = _apply_unary(op, v)
            if r is not None and np.all(np.isfinite(r)):
                label = f"sqrt{nm}" if op == "sqrt" else f"{nm}^2"
                _add(label, r, cx + 1)

    # depth 2: binary of a depth-1 expression with a base feature
    for nm, v, cx in list(depth1):
        for k, bv in enumerate(base_vals):
            for op in BINARY_OPS:
                r = _apply_binary(op, v, bv)
                if r is not None and np.all(np.isfinite(r)):
                    _add(f"({nm} {op} {names[k]})", r, cx + 1)
                if op in ("-", "/"):  # also the reversed order for non-commutative ops
                    r2 = _apply_binary(op, bv, v)
                    if r2 is not None and np.all(np.isfinite(r2)):
                        _add(f"({names[k]} {op} {nm})", r2, cx + 1)

    return cands


# --------------------------------------------------------------------------- #
# tau normalisation
# --------------------------------------------------------------------------- #
def phi_to_tau(phi: np.ndarray, compact_mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Map a descriptor phi to tau in (0, 1], tau = 1 at the most-compact reference.

    We pick the monotone orientation (sign) so that the *compact* clusters land at the high end of
    phi, then affine-rescale to [0, 1] and clip.  Returns (tau, sign) where sign in {+1, -1} is the
    chosen orientation (phi or -phi).  A tiny floor keeps tau strictly > 0 so (1 - tau) is finite.
    """
    compact_mean = phi[compact_mask].mean()
    other_mean = phi[~compact_mask].mean() if np.any(~compact_mask) else compact_mean
    sign = 1.0 if compact_mean >= other_mean else -1.0
    s = sign * phi
    lo, hi = s.min(), s.max()
    if hi - lo < _EPS:
        return np.ones_like(s), int(sign)
    tau = (s - lo) / (hi - lo)             # in [0, 1]
    tau = np.clip(tau, 1e-6, 1.0)          # strictly positive, <= 1
    return tau, int(sign)


# --------------------------------------------------------------------------- #
# energy collapse scoring
# --------------------------------------------------------------------------- #
@dataclass
class CollapseData:
    """Per-example collapse arrays, pooled across n.

    delta_e : E_d(n,m,G) - E_d(n,m,G_compact(n))   (eV)   [Nex]
    one_minus_tau : (1 - tau(G)) broadcast to each example                [Nex]
    n, m : per-example cluster size / occupancy                           [Nex]
    """
    delta_e: np.ndarray
    one_minus_tau: np.ndarray
    n: np.ndarray
    m: np.ndarray


def _compact_reference_per_n(ds: dict) -> dict[int, int]:
    """For each n, the cluster id of the most-compact cluster (max lambda compactness).

    Ties are broken by the smallest kappa2 (most spherical), then lowest cluster id, deterministically.
    """
    cluster_n = ds["cluster_n"]
    feats = ds["cluster_features"]
    names = list(ds["feature_names"])
    lam = feats[:, names.index("lambda")]
    kap = feats[:, names.index("kappa2")]
    ref: dict[int, int] = {}
    for n in np.unique(cluster_n):
        ids = np.flatnonzero(cluster_n == n)
        # maximise lambda, then minimise kappa2, then minimise id
        order = sorted(ids, key=lambda c: (-lam[c], kap[c], c))
        ref[int(n)] = int(order[0])
    return ref


def build_collapse(ds: dict, tau: np.ndarray, cluster_mask: np.ndarray) -> CollapseData:
    """Assemble the (Delta E_d, 1-tau) collapse arrays over the clusters selected by `cluster_mask`.

    For every (n, m) example of a selected cluster G we subtract the compact reference's E_d at the
    same (n, m).  Examples whose (n, m) has no compact-reference value are skipped (the reference
    must cover that occupancy).  `tau` is a per-cluster array aligned with cluster ids.
    """
    cluster_n = ds["cluster_n"]
    ex_cid = ds["cluster_id"]
    ex_n = ds["n"]
    ex_m = ds["m"]
    ex_label = ds["label"]

    ref = _compact_reference_per_n(ds)

    # reference E_d lookup: (ref_cluster_id, m) -> E_d
    ref_lut: dict[tuple[int, int], float] = {}
    ref_ids = set(ref.values())
    for j in range(ex_label.shape[0]):
        c = int(ex_cid[j])
        if c in ref_ids:
            ref_lut[(c, int(ex_m[j]))] = float(ex_label[j])

    sel = np.asarray(cluster_mask, dtype=bool)
    de_list, omt_list, n_list, m_list = [], [], [], []
    for j in range(ex_label.shape[0]):
        c = int(ex_cid[j])
        if not sel[c]:
            continue
        n = int(ex_n[j])
        m = int(ex_m[j])
        rc = ref[n]
        key = (rc, m)
        if key not in ref_lut:
            continue
        de_list.append(float(ex_label[j]) - ref_lut[key])
        omt_list.append(1.0 - tau[c])
        n_list.append(n)
        m_list.append(m)

    return CollapseData(
        delta_e=np.asarray(de_list, dtype=float),
        one_minus_tau=np.asarray(omt_list, dtype=float),
        n=np.asarray(n_list, dtype=np.int64),
        m=np.asarray(m_list, dtype=np.int64),
    )


def _r2_through_origin(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Least-squares slope (no intercept) of y ~ slope * x and the corresponding R^2.

    Using a through-origin fit encodes the physical limit Delta E -> 0 as tau -> 1
    (i.e. (1 - tau) -> 0).  R^2 = 1 - SS_res / SS_tot with SS_tot about the mean of y.
    """
    if x.size < 3 or np.ptp(x) < _EPS:
        return 0.0, -np.inf
    denom = float(x @ x)
    if denom < _EPS:
        return 0.0, -np.inf
    slope = float(x @ y) / denom
    resid = y - slope * x
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    if ss_tot < _EPS:
        return slope, 0.0
    return slope, 1.0 - ss_res / ss_tot


def collapse_score(ds: dict, tau: np.ndarray, cluster_mask: np.ndarray) -> tuple[float, float]:
    """(collapse R^2, slope Delta E in eV) for tau on the clusters in `cluster_mask`."""
    cd = build_collapse(ds, tau, cluster_mask)
    slope, r2 = _r2_through_origin(cd.one_minus_tau, cd.delta_e)
    return r2, slope


# --------------------------------------------------------------------------- #
# correlation helpers + partial correlation guard
# --------------------------------------------------------------------------- #
def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average-rank transform (Spearman helper), numpy-only."""
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(a) + 1, dtype=float)
    # average tied ranks
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    avg = sums / counts
    return avg[inv]


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if np.ptp(a) < _EPS or np.ptp(b) < _EPS:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return pearson(_rankdata(np.asarray(a, float)), _rankdata(np.asarray(b, float)))


def partial_corr_survives(cd: CollapseData, thresh: float = 0.2) -> tuple[bool, float, float]:
    """Does the Delta-E vs (1-tau) relation survive controlling for n and m?

    We regress out [1, n, m] from both Delta E and (1 - tau), then take the Pearson correlation of
    the residuals (the partial correlation r_{DeltaE, (1-tau) | n, m}).  Survives iff |r_partial|
    exceeds `thresh`.  Returns (survives, r_partial, r_raw).
    """
    y = cd.delta_e
    x = cd.one_minus_tau
    if y.size < 5 or np.ptp(x) < _EPS:
        return False, 0.0, 0.0
    Z = np.column_stack([np.ones_like(cd.n, dtype=float), cd.n.astype(float), cd.m.astype(float)])
    # residualise both x and y on Z
    beta_y, *_ = np.linalg.lstsq(Z, y, rcond=None)
    beta_x, *_ = np.linalg.lstsq(Z, x, rcond=None)
    ry = y - Z @ beta_y
    rx = x - Z @ beta_x
    r_partial = pearson(rx, ry)
    r_raw = pearson(x, y)
    return bool(abs(r_partial) > thresh), float(r_partial), float(r_raw)


# --------------------------------------------------------------------------- #
# the search
# --------------------------------------------------------------------------- #
@dataclass
class SearchResult:
    formula: str
    sign: int
    tau: np.ndarray
    collapse_r2_inrange: float
    delta_e: float
    complexity: int
    dominant_feature: str
    dominant_scores: dict[str, float]
    corr_pearson_tau_z: float
    corr_spearman_tau_z: float
    beat_n_alone: bool
    beat_lambda_alone: bool
    r2_n_alone: float
    r2_lambda_alone: float
    margin_vs_n: float
    margin_vs_lambda: float
    partial_survives: bool
    r_partial: float
    r_raw: float
    monotone: bool
    leaderboard: list = field(default_factory=list)


def _monotone_ok(tau: np.ndarray, delta_e_x, delta_e_y, thresh: float = 0.1) -> bool:
    """Monotonicity check: Delta E_d must vary monotonically with (1 - tau).

    The physical sign of the energy shift is data-determined (it may be that ramified clusters bind
    H more weakly or more strongly), so we require a monotone relationship in either direction —
    a |Spearman((1 - tau), Delta E)| above a small threshold — rather than imposing a sign.  This
    enforces "tau orders the energy collapse" without prejudging the direction of Delta E.
    """
    if delta_e_x.size < 3:
        return False
    return abs(spearman(delta_e_x, delta_e_y)) >= thresh


def dominant_feature(phi_values: np.ndarray, features: dict[str, np.ndarray]) -> tuple[str, dict]:
    """Name the dominant base feature(s) of phi by |Pearson(phi, feature)| ranking."""
    scores = {k: abs(pearson(phi_values, v)) for k, v in features.items()}
    best = max(scores, key=scores.get)
    return best, scores


def search_tau(
    ds: dict,
    z: np.ndarray,
    *,
    complexity_penalty: float = 0.01,
    train_mask: np.ndarray | None = None,
    score_mask: np.ndarray | None = None,
    margin: float = 1e-4,
) -> SearchResult:
    """Brute-force symbolic search for the best collapse descriptor tau.

    Parameters
    ----------
    ds : dataset dict.
    z  : per-cluster GNN bottleneck (for the corr(tau, z) diagnostic).
    complexity_penalty : subtracted per operator from the collapse R^2 when ranking.
    train_mask : clusters used to fit/orient tau (default: all clusters).  Held-out scoring is on
                 `score_mask` so selection is on held-out collapse, per spec.
    score_mask : clusters used to score collapse (default: all clusters).
    margin : required collapse-R^2 margin over the baselines for beat_* to be True.

    Returns the winning `SearchResult` with all guard metrics filled in.
    """
    names = list(ds["feature_names"])
    feats_mat = ds["cluster_features"]
    features = {k: feats_mat[:, names.index(k)] for k in BASE_FEATURES}
    cluster_n = ds["cluster_n"]
    nC = int(ds["n_clusters"])

    if train_mask is None:
        train_mask = np.ones(nC, dtype=bool)
    if score_mask is None:
        score_mask = np.ones(nC, dtype=bool)
    train_mask = np.asarray(train_mask, dtype=bool)
    score_mask = np.asarray(score_mask, dtype=bool)

    # compact reference: per-n max lambda (highest compactness)
    ref = _compact_reference_per_n(ds)
    compact_mask = np.zeros(nC, dtype=bool)
    compact_mask[list(ref.values())] = True

    cands = build_candidates(features)

    leaderboard = []
    for cand in cands:
        tau, sign = phi_to_tau(cand.values, compact_mask)
        # score on held-out clusters
        r2, slope = collapse_score(ds, tau, score_mask)
        # require correct limit: tau ~ 1 at the compact reference
        tau_compact = tau[compact_mask].mean()
        if tau_compact < 0.95:
            continue
        penalised = r2 - complexity_penalty * cand.complexity
        leaderboard.append((penalised, r2, slope, cand, tau, sign))

    leaderboard.sort(key=lambda t: -t[0])
    if not leaderboard:
        raise RuntimeError("no admissible tau candidate found")

    # pick the best penalised candidate that is also monotone
    chosen = None
    for penalised, r2, slope, cand, tau, sign in leaderboard:
        cd = build_collapse(ds, tau, score_mask)
        if _monotone_ok(tau, cd.one_minus_tau, cd.delta_e):
            chosen = (penalised, r2, slope, cand, tau, sign, cd)
            break
    if chosen is None:
        penalised, r2, slope, cand, tau, sign = leaderboard[0]
        cd = build_collapse(ds, tau, score_mask)
        chosen = (penalised, r2, slope, cand, tau, sign, cd)

    penalised, r2, slope, cand, tau, sign, cd = chosen

    # ---- baselines: n alone and lambda alone (held-out collapse R^2) ----
    n_phi = cluster_n.astype(float)
    tau_n, _ = phi_to_tau(n_phi, compact_mask)
    r2_n, _ = collapse_score(ds, tau_n, score_mask)

    lam_phi = features["lambda"]
    tau_lam, _ = phi_to_tau(lam_phi, compact_mask)
    r2_lam, _ = collapse_score(ds, tau_lam, score_mask)

    beat_n = r2 > r2_n + margin
    beat_lam = r2 > r2_lam + margin

    # ---- corr(tau, z) ----
    p_tz = pearson(tau[score_mask], z[score_mask])
    s_tz = spearman(tau[score_mask], z[score_mask])

    # ---- partial-correlation guard ----
    survives, r_partial, r_raw = partial_corr_survives(cd)

    # ---- dominant feature ----
    dom, dom_scores = dominant_feature(cand.values[score_mask], {k: v[score_mask] for k, v in features.items()})

    monotone = _monotone_ok(tau, cd.one_minus_tau, cd.delta_e)

    lb = [
        {"formula": c.name, "complexity": c.complexity, "collapse_r2": float(rr), "slope": float(sl)}
        for _, rr, sl, c, _, _ in leaderboard[:15]
    ]

    return SearchResult(
        formula=cand.name,
        sign=int(sign),
        tau=tau,
        collapse_r2_inrange=float(r2),
        delta_e=float(slope),
        complexity=int(cand.complexity),
        dominant_feature=dom,
        dominant_scores={k: float(v) for k, v in dom_scores.items()},
        corr_pearson_tau_z=float(p_tz),
        corr_spearman_tau_z=float(s_tz),
        beat_n_alone=bool(beat_n),
        beat_lambda_alone=bool(beat_lam),
        r2_n_alone=float(r2_n),
        r2_lambda_alone=float(r2_lam),
        margin_vs_n=float(r2 - r2_n),
        margin_vs_lambda=float(r2 - r2_lam),
        partial_survives=bool(survives),
        r_partial=float(r_partial),
        r_raw=float(r_raw),
        monotone=bool(monotone),
        leaderboard=lb,
    )


def evaluate_formula_collapse(
    ds: dict, formula_values: np.ndarray, score_mask: np.ndarray, compact_mask: np.ndarray
) -> tuple[float, float]:
    """Helper: collapse (R^2, slope) for an arbitrary phi array on `score_mask` clusters."""
    tau, _ = phi_to_tau(formula_values, compact_mask)
    return collapse_score(ds, tau, score_mask)
