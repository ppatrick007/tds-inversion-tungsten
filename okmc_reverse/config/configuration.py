"""Shared vacancy-configuration type consumed by both the CD model and the OKMC."""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class ClusterSpec:
    n: int            # vacancy cluster size
    count: int        # number of such clusters in the configuration
    m: int = 0        # H atoms per cluster (0 for the bare-vacancy P2a/b stage)


@dataclass
class Configuration:
    clusters: list[ClusterSpec]
    depth_nm: float
    area_nm2: float
    depth_profile: str = "uniform"
    depth_params: dict = field(default_factory=dict)

    def total_clusters(self) -> int:
        return sum(c.count for c in self.clusters)

    def total_vacancies(self) -> int:
        return sum(c.count * c.n for c in self.clusters)
