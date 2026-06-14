"""Uniform cell list for O(1) neighbour queries (periodic in x,y, open in z)."""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from .box import Box


class CellList:
    def __init__(self, box: Box, cutoff: float):
        self.box = box
        self.cutoff = cutoff
        self.nx = max(1, int(box.Lx // cutoff))
        self.ny = max(1, int(box.Ly // cutoff))
        self.nz = max(1, int(box.Lz // cutoff))
        self._cells: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        self._pos = None

    def _cell_of(self, p):
        cx = int(p[0] // (self.box.Lx / self.nx)) % self.nx
        cy = int(p[1] // (self.box.Ly / self.ny)) % self.ny
        cz = min(max(int(p[2] // (self.box.Lz / self.nz)), 0), self.nz - 1)
        return cx, cy, cz

    def build(self, positions):
        self._pos = np.asarray(positions, float)
        self._cells.clear()
        for i, p in enumerate(self._pos):
            self._cells[self._cell_of(p)].append(i)

    def neighbors(self, i) -> list[int]:
        cx, cy, cz = self._cell_of(self._pos[i])
        out = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    key = ((cx + dx) % self.nx, (cy + dy) % self.ny, cz + dz)
                    if 0 <= key[2] < self.nz:
                        out.extend(j for j in self._cells.get(key, ()) if j != i)
        return out
