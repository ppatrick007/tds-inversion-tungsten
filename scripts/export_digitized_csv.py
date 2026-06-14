"""Export the hand-digitized real TDS curves used in this work to CSV (one file per condition).

Provenance: every curve here is a hand-digitization (visual, ~10% amplitude uncertainty) of the
*Experiment* trace in a published figure of Ma et al., Acta Mater. 294 (2025) 121130
(doi:10.1016/j.actamat.2025.121130), Fig. 10(a-d) -- the pre-damage deuterium-TDS series at
300/450/600/800 K, all recorded at a 3 K/min oven ramp. The underlying experimental data belong to
those authors; we redistribute only our digitization of the published figure, for reproducibility.

The CSV header records source panel, units, heating rate, and the ~10% digitization uncertainty.
"""
import os
import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.p6_multicurve_validation import REAL_CURVES

OUT = os.path.join(_ROOT, "data", "digitized")
PANEL = {300: "Fig.10a", 450: "Fig.10b", 600: "Fig.10c", 800: "Fig.10d"}
SOURCE = ("Ma et al., Acta Materialia 294 (2025) 121130, doi:10.1016/j.actamat.2025.121130; "
          "hand-digitized (~10%) from the Experiment trace")


def main():
    os.makedirs(OUT, exist_ok=True)
    for Tpre in sorted(REAL_CURVES):
        T, r = REAL_CURVES[Tpre]
        path = os.path.join(OUT, f"ma2025_{PANEL[Tpre].replace('.', '').lower()}_predamage_{Tpre}K_3Kmin.csv")
        with open(path, "w") as f:
            f.write(f"# source: {SOURCE}, panel {PANEL[Tpre]}\n")
            f.write(f"# pre-damage temperature: {Tpre} K; heating rate: 3 K/min (0.05 K/s)\n")
            f.write("# columns: T_K (temperature, K), rate (desorption rate, arb. per-panel units; "
                    "Shape only -- absolute scale not used)\n")
            f.write("# digitization uncertainty: ~10% (visual hand-digitization of a raster figure)\n")
            f.write("T_K,rate\n")
            for Ti, ri in zip(T, r):
                f.write(f"{float(Ti):.1f},{float(ri):.4f}\n")
        print(f"wrote {os.path.relpath(path, _ROOT)}  ({len(T)} points)")


if __name__ == "__main__":
    main()
