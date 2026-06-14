# scripts/p7_calibrate_oracle.py
"""Calibrate the geometric oracle to the real DFT table; write a fingerprinted artifact + figure.

Usage: python scripts/p7_calibrate_oracle.py
"""
from __future__ import annotations
import hashlib
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.path.insert(0, _ROOT)

from okmc_reverse.energy_model import calibrate as CAL
from okmc_reverse.energy_model import site_model as SM
from okmc_reverse.geometry import features as F


def code_fingerprint() -> str:
    """SHA1 over the source files that determine this artifact (P6-style staleness guard)."""
    paths = [
        os.path.abspath(__file__),
        os.path.abspath(CAL.__file__),
        os.path.abspath(SM.__file__),
        os.path.abspath(F.__file__),
        os.path.join(_ROOT, "okmc_reverse", "forward", "data", "binding_H.csv"),
    ]
    h = hashlib.sha1()
    for p in sorted(paths):
        try:
            with open(p, "rb") as fh:
                h.update(fh.read())
        except OSError:
            h.update(b"MISSING")
    return h.hexdigest()


def main() -> None:
    fit = CAL.calibrate(seed=0)
    rmse = fit["rmse"]
    print(f"oracle RMSE on 253 real DFT entries: {rmse:.4f} eV")
    print(f"residual slope vs n: {fit['residual_slope_n']:+.4f} | vs filling: {fit['residual_slope_fill']:+.4f}")
    print(f"params: {fit['params']}")

    os.makedirs(os.path.join(_ROOT, "artifacts"), exist_ok=True)
    out = os.path.join(_ROOT, "artifacts", "p7_oracle_calibration.npz")
    np.savez(out,
             params=fit["params"].to_vec(),
             rmse=rmse,
             residual_slope_n=fit["residual_slope_n"],
             residual_slope_fill=fit["residual_slope_fill"],
             residuals=fit["residuals"],
             n_arr=fit["n_arr"], m_arr=fit["m_arr"], fill=fit["fill"],
             code_fingerprint=code_fingerprint())

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].scatter(fit["n_arr"], fit["residuals"], s=10, alpha=0.6)
    ax[0].axhline(0, color="k", lw=0.6); ax[0].set_xlabel("n"); ax[0].set_ylabel("residual (eV)")
    ax[0].set_title(f"RMSE = {rmse:.3f} eV")
    ax[1].scatter(fit["fill"], fit["residuals"], s=10, alpha=0.6, color="tab:orange")
    ax[1].axhline(0, color="k", lw=0.6); ax[1].set_xlabel("filling fraction m/m_max")
    fig.tight_layout()
    fig.savefig(os.path.join(_ROOT, "artifacts", "p7_oracle_calibration.png"), dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
