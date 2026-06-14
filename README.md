# Calibrated Bayesian inversion of H/D thermal-desorption spectra in tungsten

Simulation-based-inference (SBI) inversion of hydrogen/deuterium thermal-desorption spectroscopy
(TDS) into a **de-trapping-energy spectrum** in tungsten, with the energy→configuration
(`Vac_nH_m`) degeneracy represented explicitly as a posterior. This repository holds the code and
the digitized data supporting the manuscript.

> **Scope.** The inverse returns a *posterior over the de-trapping-energy spectrum* with
> uncertainty quantification, not a unique vacancy configuration. The energy→configuration map is
> many-to-one and is reported as a degenerate set. Real curves are hand-digitized (~10%) deuterium
> data inverted with an H-parameterised forward, and the absolute scale is imposed, so only spectral
> **shape** and **peak positions** are trustworthy. See the manuscript limitations section.

## Install

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt    # pinned: sbi 0.26.1, torch 2.12, numpy 2.4, scipy 1.17
pip install -e .                   # installs the okmc_reverse package
```

## Layout

| path | what |
|---|---|
| `okmc_reverse/forward/` | re-trapping-aware 1-D cluster-dynamics forward (`cd.py`) + DFT energetics (`physics.py`) |
| `okmc_reverse/okmc/` | gold-standard spatial OKMC with FPKMC walk-on-spheres (forward-fidelity anchor) |
| `okmc_reverse/config/energy_spectrum.py` | continuous `theta_E` parameterisation (K=2 Gaussian energy modes + trap/domain depth, with a K=3 extension for the external curve) |
| `okmc_reverse/inference/` | joint multi-condition fit, configuration posterior, multi-β Kissinger |
| `okmc_reverse/geometry/`, `okmc_reverse/gnn/` | cluster geometry descriptors and the graph-neural-network surrogate of the DFT-calibrated binding oracle |
| `okmc_reverse/calibration.py` | fitted CD↔OKMC temperature warp (`okmc_reverse/data/warp.json`, ΔT≈50.6 K) |
| `scripts/p6_*.py`, `scripts/p8_*.py` | the experiments that produce every paper figure/number |
| `data/digitized/*.csv` | hand-digitized Ma et al. Fig. 10(a–d) curves (run `scripts/export_digitized_csv.py`) |
| `data/external/*.csv` | the independent Wielunska et al. self-ion-damaged-W curve used for external validation |
| `tests/` | `pytest` suite (mark `slow` for the heavy multi-condition fits) |

## Reproduce the paper numbers

Each script prints its results and writes a cached `.npz` (and a `.png`) under `artifacts/`. The
artifact `.npz` files store a `code_fingerprint` so tests detect and refuse a stale cache.

```bash
python scripts/p6_energy_inverse.py          # headline: real Fig.10b direct fit + ABC + config + held-out SBC
python scripts/p6_recovery_validation.py     # synthetic ground-truth recovery + coverage (leakage-free)
python scripts/p6_multicurve_validation.py   # pre-damage series + boundary-hit sensitivity + multi-source table
python scripts/p6_joint_multicondition.py    # shared-energy joint fit (loads the multicurve artifact)
python scripts/p6_degeneracy_breaking.py     # complementary-data degeneracy collapse (synthetic inputs)
python scripts/p6_multibeta_kissinger.py     # multi-heating-rate tightening (synthetic demonstration)
python scripts/p6_residual_study.py          # robustness + warp ΔT sensitivity table
python scripts/p8_wielunska_external.py      # external validation on an independent damaged-W curve
python scripts/p8_wielunska_modelselect.py   # K=1/2/3 model selection (AICc/BIC) for that curve
```

Run the tests (skip the heavy fits with `-m 'not slow'`):

```bash
pytest -q                 # full suite (uses the cached artifacts above)
pytest -q -m 'not slow'   # fast subset
```

## Data & code availability

Digitized curves are in `data/digitized/` and `data/external/`. This repository is archived on
Zenodo under the concept DOI [10.5281/zenodo.20695104](https://doi.org/10.5281/zenodo.20695104),
which always resolves to the latest archived version. The curves are digitizations of published
figures — Ma et al., *Acta Materialia* **294** (2025) 121130, and Wielunska et al., *Nuclear
Fusion* **60** (2020) 096002 — and the underlying experimental data belong to those authors.

## License

Released under the MIT License; see `LICENSE`.
