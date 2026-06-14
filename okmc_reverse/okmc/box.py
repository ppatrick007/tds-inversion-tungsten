"""3D simulation box: periodic in x,y; open (surfaces) in z."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Box:
    Lx: float
    Ly: float
    Lz: float

    def minimum_image_delta(self, p, q) -> np.ndarray:
        d = np.asarray(p, float) - np.asarray(q, float)
        d[0] -= self.Lx * round(d[0] / self.Lx)
        d[1] -= self.Ly * round(d[1] / self.Ly)
        return d

    def distance(self, p, q) -> float:
        return float(np.linalg.norm(self.minimum_image_delta(p, q)))

    def wrap_xy(self, p) -> np.ndarray:
        w = np.asarray(p, float).copy()
        w[0] %= self.Lx
        w[1] %= self.Ly
        return w
