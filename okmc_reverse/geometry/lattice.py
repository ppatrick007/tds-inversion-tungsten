# okmc_reverse/geometry/lattice.py
"""Integer bcc-W lattice: site encoding, neighbour shells, cartesian map, canonical hashing.

A bcc lattice point is the integer triple (x, y, z) with x, y, z all the same parity
(x ≡ y ≡ z mod 2). One integer unit = a/2 in real space, so:
  * 1NN are the 8 cube-diagonal offsets (±1, ±1, ±1)  -> distance a·√3/2 (bcc first shell);
  * 2NN are the 6 axis offsets (±2, 0, 0) & perms     -> distance a       (bcc second shell).
This keeps every coordinate an integer (exact hashing) while reproducing the bcc geometry.
"""
from __future__ import annotations
import itertools
import numpy as np

from ..forward.physics import A0_NM as A_NM  # 0.3173 nm, the single source of truth

NN1: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, dz) for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)
)  # 8 first neighbours
NN2: tuple[tuple[int, int, int], ...] = (
    (2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 2), (0, 0, -2)
)  # 6 second neighbours

Site = tuple[int, int, int]


def is_site(s: Site) -> bool:
    """True iff (x, y, z) lies on the bcc sublattice (all coords same parity)."""
    x, y, z = s
    return (x % 2) == (y % 2) == (z % 2)


def neighbors(s: Site, shell: int = 1) -> list[Site]:
    """The 8 (shell=1) or 6 (shell=2) neighbour sites of `s`."""
    offs = NN1 if shell == 1 else NN2
    return [(s[0] + o[0], s[1] + o[1], s[2] + o[2]) for o in offs]


def to_cart(s: Site) -> np.ndarray:
    """Cartesian coordinate (nm); one integer unit = a/2."""
    return 0.5 * A_NM * np.asarray(s, dtype=float)


def _point_group_ops() -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
    """The 48 cubic point-group ops as (axis-permutation, sign-triple) pairs."""
    ops = []
    for perm in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((1, -1), repeat=3):
            ops.append((perm, signs))
    return ops


OPS = _point_group_ops()


def _apply(op, s: Site) -> Site:
    perm, signs = op
    return (signs[0] * s[perm[0]], signs[1] * s[perm[1]], signs[2] * s[perm[2]])


def canonical(cluster) -> tuple:
    """Translation- and point-group-invariant canonical key for a set of sites.

    For each of the 48 ops, rotate the cluster, shift its per-axis min corner to the origin,
    and take the sorted coordinate tuple; the lexicographically smallest such tuple is the
    canonical key. Two clusters share a key iff they are equal up to a cubic symmetry op plus
    a translation -> exact, hashable dedup.
    """
    best = None
    for op in OPS:
        pts = [_apply(op, s) for s in cluster]
        mx = min(p[0] for p in pts)
        my = min(p[1] for p in pts)
        mz = min(p[2] for p in pts)
        key = tuple(sorted((p[0] - mx, p[1] - my, p[2] - mz) for p in pts))
        if best is None or key < best:
            best = key
    return best
