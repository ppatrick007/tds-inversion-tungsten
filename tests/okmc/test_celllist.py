import numpy as np
from okmc_reverse.okmc.box import Box
from okmc_reverse.okmc.celllist import CellList

def _brute(box, pos, i, cutoff):
    return sorted(j for j in range(len(pos))
                  if j != i and box.distance(pos[i], pos[j]) <= cutoff)

def test_celllist_matches_bruteforce():
    rng = np.random.default_rng(0)
    box = Box(50.0, 50.0, 200.0)
    pos = np.column_stack([rng.uniform(0, 50, 200), rng.uniform(0, 50, 200), rng.uniform(0, 200, 200)])
    cutoff = 5.0
    cl = CellList(box, cutoff); cl.build(pos)
    for i in range(0, 200, 7):
        got = sorted(j for j in cl.neighbors(i) if box.distance(pos[i], pos[j]) <= cutoff)
        assert got == _brute(box, pos, i, cutoff)
