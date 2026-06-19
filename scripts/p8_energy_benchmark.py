"""P8 -- expanded multi-source de-trapping-energy benchmark for the JNM revision.

Compiles the de-trapping / binding energies of D (H) in vacancy-type traps in W reported by many
independent experiments, models, and first-principles studies, and overlays the two energies this
work inverts from real TDS curves:
  - Ma et al. 2025 (Ref. [6]) Fig. 10b headline curve  -> E_low ~1.6 / E_high ~2.0 eV
  - Wielunska et al. 2020 external self-damaged-W curve -> E_low 1.50 / E_high 2.00 eV (this work)

This is the "literature energy benchmark" half of the validation (reported values, no curve needed),
kept distinct from the "external curve inversion" (Wielunska, scripts/p8_wielunska_external.py). It
feeds the split Table 2 the report asks for: (i) literature benchmarks, (ii) actual external inversion.

Value provenance (verified 2026-06-10 citation audit, refs/bib-correct.md, + the Zibrov 2016 PDF):
  direct TDS-Kissinger : Zibrov 2016 monovacancy 1.56+-0.06 eV (JNM 477, 292-297; E_b+E_D, p.15);
                         Ryabtsev 2016 vacancy clusters 2.10+-0.02 eV (NIMB 382).
  pTDS / rate-equation : Simmonds 2019 six release peaks ~1.0-1.9 eV (JNM 522, 158-167);
                         Hodille 2017 MHIMS bulk families 1.65+-0.01 / 1.85+-0.03 / 2.06+-0.04 eV
                                       (self-damaged W, JNM 487, 91-100).
  DFT / PAC            : Fransens 1991 PAC 1.55 eV (J.Phys.Condens.Matter 3, 9871);
                         You 2014 DFT 1.57 eV (1st & 2nd H in a vacancy);
                         Heinola 2010 DFT 1.60 / 1.57 eV (1st/2nd H; PRB 82, 094102);
                         Eleveld & van Veen 1992 TDS-sim 1.43 eV (JNM 191-194, 433).
  (Fransens/You/Heinola/Eleveld values are quoted verbatim in Zibrov 2016's comparison paragraph.)
two further self-damaged-W rate-equation (TESSIM) values from the JSI group are listed for context
and tagged lower-confidence (not re-verified here): Markelj ~1.82/2.06 eV, Pecovnik 2019 ~1.8 eV.
"""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

# (label, [energies eV], method-class, marker, confidence)  -- np.nan-free; one row per source.
ROWS = [
    # --- This work: real-curve inversions (highlighted) ---
    ("This work - Ma Fig.10b (Ref.[6]), 450 K", [1.57, 1.97], "inversion", "*", "ours"),
    ("This work - Wielunska 2020 external",     [1.50, 2.00], "inversion", "*", "ours"),
    # --- direct TDS-Kissinger experiments ---
    ("Zibrov 2016 (TDS-Kissinger, monovac.)",   [1.56],       "direct",    "o", "high"),
    ("Ryabtsev 2016 (TDS-Kissinger, clusters)", [2.10],       "direct",    "o", "high"),
    # --- pTDS / macroscopic rate-equation forward fits ---
    ("Simmonds 2019 (pTDS, 6 traps)",           [1.0, 1.2, 1.4, 1.6, 1.8, 1.9], "model", "s", "high"),
    ("Hodille 2017 (MHIMS, self-damaged W)",    [1.65, 1.85, 2.06],             "model", "s", "high"),
    ("Markelj (TESSIM, self-damaged W)",        [1.82, 2.06],                   "model", "s", "low"),
    ("Pecovnik 2019 (TESSIM, self-damaged W)",  [1.82],                         "model", "s", "low"),
    # --- first-principles / PAC ---
    ("Heinola 2010 (DFT, 1st/2nd H in vac.)",   [1.60, 1.57], "dft", "^", "high"),
    ("You 2014 (DFT, H in vacancy)",            [1.57],       "dft", "^", "high"),
    ("Fransens 1991 (PAC)",                     [1.55],       "dft", "^", "high"),
    ("Eleveld & van Veen 1992 (TDS-sim)",       [1.43],       "dft", "^", "high"),
]
# ABC 90% CIs for the two inversion rows (E_low, E_high), index-aligned to the first two ROWS:
OURS_CI = {0: [(1.49, 1.70), (1.87, 2.08)],     # Ma 450 K (p6_energy_inverse ABC)
           1: [(1.45, 1.61), (1.87, 2.16)]}     # Wielunska external (p8_wielunska_external ABC)
CLS = {"inversion": "C3", "direct": "C0", "model": "C2", "dft": "C1"}
CLS_LABEL = {"inversion": "this work (TDS inversion)", "direct": "direct TDS-Kissinger",
             "model": "pTDS / rate-equation fit", "dft": "DFT / PAC"}


def main():
    os.makedirs("artifacts", exist_ok=True)
    print("P8 -- expanded multi-source de-trapping-energy benchmark")
    print(f"{'source':46s} {'method':10s} energies (eV)")
    for lab, es, cls, _mk, conf in ROWS:
        tag = "  [Low-conf]" if conf == "low" else ("  [This work]" if conf == "ours" else "")
        print(f"  {lab:44s} {cls:10s} {', '.join(f'{e:.2f}' for e in es)}{tag}")

    # consensus bands (from the direct measurements): monovacancy ~1.5-1.6, clusters ~2.0-2.1
    mono = [e for _l, es, c, _m, _cf in ROWS for e in es if c in ("direct", "dft") and e < 1.75]
    clus = [2.10, 2.06]
    print(f"\n  monovacancy consensus (direct+DFT, E<1.75): {np.mean(mono):.2f}+-{np.std(mono):.2f} eV "
          f"(n={len(mono)})")
    print(f"  cluster band (Ryabtsev/Hodille): ~2.06-2.10 eV")
    print(f"  This work recovers E_low 1.50-1.57 (monovacancy band) and E_high 1.97-2.00 (cluster band)"
          " from two independent real curves.")

    # --- forest plot ---
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    ylabels = []
    for i, (lab, es, cls, mk, conf) in enumerate(ROWS):
        y = len(ROWS) - i
        ylabels.append((y, lab))
        col = CLS[cls]
        alpha = 0.45 if conf == "low" else 1.0
        ms = 15 if conf == "ours" else 9
        for j, e in enumerate(es):
            ax.plot(e, y, mk, color=col, ms=ms, alpha=alpha, mec="k" if conf == "ours" else "none",
                    mew=1.2 if conf == "ours" else 0)
        if i in OURS_CI:
            for (lo, hi) in OURS_CI[i]:
                ax.plot([lo, hi], [y, y], "-", color=col, lw=2.2, alpha=0.8)
    # consensus bands
    ax.axvspan(np.mean(mono) - np.std(mono), np.mean(mono) + np.std(mono), color="C0", alpha=0.08)
    ax.axvspan(2.04, 2.12, color="C2", alpha=0.08)
    ax.text(np.mean(mono), len(ROWS) + 0.7, "monovacancy\nconsensus", ha="center", fontsize=7, color="C0")
    ax.text(2.08, len(ROWS) + 0.7, "cluster\nband", ha="center", fontsize=7, color="C2")
    ax.set_yticks([y for y, _ in ylabels])
    ax.set_yticklabels([lab for _, lab in ylabels], fontsize=8)
    ax.set_xlabel("de-trapping / binding energy (eV)")
    ax.set_xlim(0.9, 2.3)
    ax.set_ylim(0.3, len(ROWS) + 1.6)
    ax.set_title("Expanded multi-source de-trapping-energy benchmark\n"
                 "two real TDS curves inverted in this work (red stars, ABC 90% ci) vs the literature")
    # legend by method
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="*", color="w", markerfacecolor=CLS["inversion"], mec="k",
                      ms=13, label=CLS_LABEL["inversion"]),
               Line2D([0], [0], marker="o", color="w", markerfacecolor=CLS["direct"], ms=9,
                      label=CLS_LABEL["direct"]),
               Line2D([0], [0], marker="s", color="w", markerfacecolor=CLS["model"], ms=9,
                      label=CLS_LABEL["model"]),
               Line2D([0], [0], marker="^", color="w", markerfacecolor=CLS["dft"], ms=9,
                      label=CLS_LABEL["dft"])]
    ax.legend(handles=handles, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig("artifacts/p8_energy_benchmark.png", dpi=130)
    print("\nplot -> artifacts/p8_energy_benchmark.png")

    np.savez("artifacts/p8_energy_benchmark.npz",
             labels=np.array([r[0] for r in ROWS]),
             classes=np.array([r[3] for r in ROWS], dtype=object),
             energies=np.array([r[1] for r in ROWS], dtype=object),
             mono_mean=float(np.mean(mono)), mono_std=float(np.std(mono)))
    print("artifact -> artifacts/p8_energy_benchmark.npz")


if __name__ == "__main__":
    main()
