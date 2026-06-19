"""Shared Matplotlib style + layout helpers so every manuscript figure is legible.

The paper (``paper/main.tex``) is ``elsarticle [preprint,12pt]``, single column,
``\\textwidth = 390pt = 5.40 in``.  Figures are embedded at ``width=\\textwidth`` and
authored near that width (~5.5 in, scale ~1.0), so the authored font points are
essentially the on-page points.

Design rules (from review feedback):
  * at most two panels per row, so each panel stays ~2.7 in wide and the data --
    not the axis labels/ticks -- dominates the panel;
  * small axis furniture (8 pt labels, 7 pt ticks/legends, 9 pt titles);
  * a 3-panel figure is laid out 2-on-top + 1-centred-below via :func:`three_panel`.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt

COL2 = (5.5, 2.75)     # one row of 2 panels
TRI = (5.5, 4.7)       # 3 panels: 2 on top, 1 centred below
GRID32 = (5.5, 6.2)    # 6 panels: 3 rows x 2 cols


def apply_paper_style():
    """Set Matplotlib rcParams: small, data-first axis furniture for a 12 pt paper."""
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.titleweight": "normal",
        "axes.titlepad": 3.0,
        "axes.labelsize": 8,
        "axes.labelpad": 2.0,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "legend.fontsize": 7,
        "legend.framealpha": 0.85,
        "legend.borderpad": 0.3,
        "legend.labelspacing": 0.3,
        "legend.handlelength": 1.5,
        "lines.linewidth": 1.5,
        "axes.linewidth": 0.7,
    })


def three_panel():
    """Return ``(fig, axA, axB, axC)`` for a 3-panel figure laid out 2-on-top +
    1-centred-below, so no row has more than two panels."""
    apply_paper_style()
    fig, axd = plt.subplot_mosaic(
        [["A", "A", "B", "B"],
         [".", "C", "C", "."]],
        figsize=TRI,
    )
    return fig, axd["A"], axd["B"], axd["C"]
