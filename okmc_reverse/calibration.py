"""CD<->OKMC temperature-warp calibration.

The mean-field CD over-counts re-trapping relative to the spatial OKMC gold standard, so
the CD TDS peak sits systematically ~30-60 K hot (see P2e). Here we learn a monotonic
temperature warp ``DeltaT(T) = peak_cd - peak_okmc`` from a set of OKMC-feasible moderate
configs (bounded cluster count -- the full-volume training configs are too dense for OKMC),
then define a calibrated CD forward that shifts the CD curve cooler by ``DeltaT`` so its
peaks line up with the OKMC (and, through it, with reality).

Scope (stated wherever this is used): the warp is fit on moderate-density configs
and then extrapolated to the higher-density training configs -- the offset is regime
dependent, so this closes the CD<->OKMC part of the gap, not necessarily the full CD<->real
gap (which also includes D-vs-H, digitization, and protocol differences).
"""
from __future__ import annotations

import numpy as np

from .config.configuration import ClusterSpec, Configuration
from .compare import cd_tds
from .forward import physics

# Bounded-density moderate-config defaults. The area is chosen (per total cluster count and
# depth) so the mean inter-cluster spacing c^(-1/3) is ~13 nm -- the re-trapping regime where
# the CD<->OKMC offset is real -- while the total cluster count and the H load (count*m, which
# sets n_retrap and therefore the OKMC wall time) stay bounded so the run is feasible.
_SMALL_SIZES = (1, 2, 3, 4)        # low binding -> low-T peak
_LARGE_SIZES = (5, 7, 9, 11, 13, 15)  # high binding -> high-T peak
_CALIB_SIZES = (1, 2, 3, 4, 6, 8, 10, 12, 15)  # span the TDS peak window for the warp fit
_TARGET_SPACING_NM = 13.0          # mean inter-cluster spacing target (re-trapping present)
_FILL_RANGE = (0.3, 0.8)           # H/Vac fill range -- bounded so n_retrap (OKMC cost) stays modest
# Bound the H load (count*m) per population. n_retrap (and OKMC wall time) grows ~with the
# number of de-trapping H events; in the timing sweep, capping count*m near 600 kept
# every single-population compare_tds(n_T_steps=60) under ~12 s wall (BLAS pinned).
_MAX_H_LOAD = 600


def _fill_m(rng, n: int) -> int:
    """Random H fill in _FILL_RANGE H/Vac for a Vac_n cluster, capped by DFT max_H(n)."""
    m = int(round(float(rng.uniform(*_FILL_RANGE)) * n))
    m = min(max(m, 1), physics.max_H(n))
    while m > 0 and not physics.has_binding_H(n, m):
        m -= 1
    return max(m, 1)


def _area_for_spacing(total_count: int, depth_nm: float) -> float:
    """Box area (nm^2) so the mean inter-cluster spacing (vol/count)^(1/3) ~= target."""
    return (_TARGET_SPACING_NM ** 3) * total_count / depth_nm


def moderate_config(rng, *, max_count: int = 200, depth_nm: float = 250.0) -> Configuration:
    """A bounded, OKMC-feasible two-population Configuration with re-trapping present.

    A small-cluster population (Vac1-4) and a large-cluster population (Vac5-15), each at a
    random count <= ``max_count`` and a random H fill, placed in a box whose area is sized so
    the mean inter-cluster spacing is ~``_TARGET_SPACING_NM`` (dense enough that spatial
    re-trapping -- the source of the CD<->OKMC offset -- is active), at fixed ``depth_nm``.

    NOTE on the peak metric: a *two-population* TDS is bimodal, and a global-argmax "peak"
    flips between the two modes from config to config -- so the raw two-population (peak_cd,
    peak_okmc) offset is metric-ambiguous (sign flips). The warp is therefore measured on
    single-population configs (``single_population_config`` / ``calibration_configs``), where
    each curve has one clear peak and the CD-hot offset is unambiguous. This builder remains
    the general OKMC-feasible two-population factory used elsewhere.
    """
    n_small = int(rng.integers(max_count // 2, max_count + 1))
    n_large = int(rng.integers(max_count // 4, max_count + 1))
    size_small = int(rng.choice(_SMALL_SIZES))
    size_large = int(rng.choice(_LARGE_SIZES))
    specs = [ClusterSpec(size_small, n_small, _fill_m(rng, size_small)),
             ClusterSpec(size_large, n_large, _fill_m(rng, size_large))]
    total = n_small + n_large
    return Configuration(specs, depth_nm=depth_nm,
                         area_nm2=_area_for_spacing(total, depth_nm))


def single_population_config(rng, *, size: int | None = None, max_count: int = 180,
                             depth_nm: float = 250.0) -> Configuration:
    """A bounded single-population (one cluster size) Configuration with one clear TDS peak.

    The H load ``count*m`` is capped at ``_MAX_H_LOAD`` so the OKMC ramp stays fast and uniform
    in wall time. With one population the de-trapping spectrum is unimodal, so peak_cd and
    peak_okmc are unambiguous and ``DeltaT = peak_cd - peak_okmc`` is the genuine, consistently
    CD-hot re-trapping over-count (frac_hot = 1.0 in that sweep).
    """
    n = int(rng.choice(_CALIB_SIZES)) if size is None else int(size)
    m = _fill_m(rng, n)
    count = int(rng.integers(max_count // 2, max_count + 1))
    if count * m > _MAX_H_LOAD:                       # cap H load -> bounded OKMC wall time
        count = max(20, _MAX_H_LOAD // m)
    specs = [ClusterSpec(n, count, m)]
    return Configuration(specs, depth_nm=depth_nm,
                         area_nm2=_area_for_spacing(count, depth_nm))


def calibration_configs(rng, n: int, *, depth_nm: float = 250.0) -> list[Configuration]:
    """``n`` single-population configs whose sizes span the TDS peak window (for the warp fit).

    Sizes are swept across ``_CALIB_SIZES`` (low->high binding, low->high peak T) so the fitted
    ``DeltaT(T)`` covers the full ramp window rather than clustering at one temperature.
    """
    sizes = [_CALIB_SIZES[i % len(_CALIB_SIZES)] for i in range(n)]
    return [single_population_config(rng, size=s, depth_nm=depth_nm) for s in sizes]


# --- temperature warp ----------------------------------------------------------------------
# A warp is a dict {"kind": "const"|"linear", ...}. DeltaT(T) is the amount the CD peak sits
# above the OKMC peak at temperature T; the calibrated forward shifts the CD curve cooler by
# DeltaT (sampling rate at T+DeltaT) so its peak moves to T-DeltaT, onto the OKMC.
_CONST_VS_LINEAR_CORR = 0.45   # |corr(DeltaT, peak_cd)| above this -> a linear warp is justified


def fit_warp(peak_cd, peak_okmc) -> dict:
    """Fit DeltaT(T) = peak_cd - peak_okmc as a constant or a linear function of T.

    If DeltaT shows no real trend with temperature (|corr| small) a constant shift is the
    low-variance choice; if it trends, fit DeltaT = a + b*T (linear). Returns
    {"kind": "const", "dT": ...} or {"kind": "linear", "a": ..., "b": ...}.
    """
    peak_cd = np.asarray(peak_cd, float)
    peak_okmc = np.asarray(peak_okmc, float)
    dT = peak_cd - peak_okmc
    if len(dT) < 3 or peak_cd.std() < 1e-6 or dT.std() < 1e-6:
        return {"kind": "const", "dT": float(np.mean(dT))}
    corr = float(np.corrcoef(peak_cd, dT)[0, 1])
    if abs(corr) >= _CONST_VS_LINEAR_CORR:
        b, a = np.polyfit(peak_cd, dT, 1)
        return {"kind": "linear", "a": float(a), "b": float(b)}
    return {"kind": "const", "dT": float(np.mean(dT))}


def warp_dT(T, warp) -> np.ndarray:
    """Evaluate DeltaT(T) for the fitted warp (>=0 clamp: a warp never pushes the CD hotter)."""
    T = np.asarray(T, float)
    if warp["kind"] == "const":
        dT = np.full_like(T, warp["dT"])
    elif warp["kind"] == "linear":
        dT = warp["a"] + warp["b"] * T
    else:
        raise ValueError(f"unknown warp kind {warp['kind']!r}")
    return np.maximum(dT, 0.0)


def apply_warp(centers, rate, warp) -> np.ndarray:
    """Shift a CD TDS curve cooler by DeltaT(T): rate_cal(T) = rate(T + DeltaT(T)).

    Sampling the original curve at the hotter temperature T+DeltaT and assigning it to T moves
    every feature (the peak in particular) down by DeltaT, lining the CD peak up with the OKMC.
    Out-of-range samples -> 0 (edges of the ramp window).
    """
    centers = np.asarray(centers, float)
    rate = np.asarray(rate, float)
    dT = warp_dT(centers, warp)
    return np.interp(centers + dT, centers, rate, left=0.0, right=0.0)


def cd_tds_calibrated(config: Configuration, *, beta: float = 0.05, T_edges,
                      warp, cd_n_points: int = 40):
    """The calibrated CD forward: run the mean-field CD, then warp it cooler by DeltaT(T).

    Returns (centers, rate_calibrated) on the same bins as cd_tds. With a zero/empty warp this
    reduces exactly to cd_tds, so it is a strict superset of the raw forward.
    """
    centers, rate = cd_tds(config, beta=beta, T_edges=T_edges, cd_n_points=cd_n_points)
    return centers, apply_warp(centers, rate, warp)


# --- warp persistence ----------------------------------------------------------------------
# The fitted warp is tiny (kind + 1-2 floats) and is the only thing the dataset regeneration
# and the Fig.10b re-inversion need from the (expensive, gitignored) OKMC paired set, so it is
# saved as a small tracked JSON next to the package -- reproducible without re-running OKMC.
import json as _json
import os as _os

WARP_PATH = _os.path.join(_os.path.dirname(__file__), "data", "warp.json")


def save_warp(warp: dict, path: str = WARP_PATH) -> None:
    with open(path, "w") as f:
        _json.dump(warp, f, indent=2, sort_keys=True)


def load_warp(path: str = WARP_PATH) -> dict:
    with open(path) as f:
        return _json.load(f)
