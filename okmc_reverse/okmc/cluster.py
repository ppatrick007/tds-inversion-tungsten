"""Discrete vacancy-cluster objects and instantiation from a Configuration."""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from ..config.configuration import Configuration
from ..forward import physics
from .box import Box

_A0_NM = physics.A0_NM
_OMEGA_NM3 = _A0_NM**3 / 2.0
_R0_NM = math.sqrt(3.0) * _A0_NM / 4.0    # half the 1st-nn distance
_CAPTURE_SKIN_NM = 0.01                   # si capture-shell skin


@dataclass
class VacancyCluster:
    x: float
    y: float
    z: float
    n: int
    m: int = 0          # trapped hydrogen atoms


def _ws_radius_nm(n: int) -> float:
    return (3.0 * n * _OMEGA_NM3 / (4.0 * math.pi)) ** (1.0 / 3.0)


def cluster_radius_nm(n: int) -> float:
    """Capture radius (nm) of a Vac_n cluster, si r_Vac_n = (r0+0.01) + [ws(n)-ws(1)]."""
    return (_R0_NM + _CAPTURE_SKIN_NM) + (_ws_radius_nm(n) - _ws_radius_nm(1))


def reaction_radius_nm(n: int, k: int) -> float:
    """Two clusters react/merge when centre separation < sum of capture radii."""
    return cluster_radius_nm(n) + cluster_radius_nm(k)


def instantiate_clusters(config: Configuration, box: Box, rng) -> list[VacancyCluster]:
    clusters: list[VacancyCluster] = []
    for spec in config.clusters:
        for _ in range(spec.count):
            x = rng.uniform(0.0, box.Lx)
            y = rng.uniform(0.0, box.Ly)
            if config.depth_profile == "uniform":
                z = rng.uniform(0.0, box.Lz)
            else:
                raise ValueError(f"unknown depth_profile {config.depth_profile!r}")
            clusters.append(VacancyCluster(x, y, z, spec.n, spec.m))
    return clusters
