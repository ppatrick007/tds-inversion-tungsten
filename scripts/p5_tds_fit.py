"""Direct fit of the real Fig.10b D-TDS as a non-negative superposition of first-order
(Polanyi-Wigner) de-trapping peaks over a continuous de-trapping-energy grid -- the
continuous parameterisation the root-cause analysis pointed to. Answers: can we fit the
real TDS properly, and what de-trapping-energy spectrum does it imply?
"""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import nnls
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from okmc_reverse.forward import physics

Tk = np.array([450,480,510,540,570,590,610,640,670,695,720,750,775,800,840,880,920,960,1000.])
rk = np.array([0.05,0.2,0.5,0.9,1.25,1.40,1.35,1.15,0.95,0.85,1.0,1.30,1.25,0.95,0.55,0.2,0.06,0.01,0.0])
BETA = 3.0/60.0
EDGES = np.arange(300.0, 1001.0, 12.0); CENTERS = 0.5*(EDGES[:-1]+EDGES[1:])
KB = physics.KB_EV


def pw_curve(E):
    """First-order Polanyi-Wigner desorption-rate curve on CENTERS for de-trapping energy E."""
    nu = physics.attempt_freq_detrap(E - physics.EH_MIGRATION)     # binding = E - H migration
    def rhs(T, N):
        return -(nu/BETA) * N * np.exp(-E/(KB*T))
    sol = solve_ivp(rhs, (CENTERS[0], CENTERS[-1]), [1.0], t_eval=CENTERS, method="LSODA",
                    rtol=1e-8, atol=1e-12)
    rate = nu * sol.y[0] * np.exp(-E/(KB*CENTERS))
    return rate


def main():
    obs = np.interp(CENTERS, Tk, rk, left=0.0, right=0.0); obs = obs/obs.max()
    E_grid = np.linspace(1.45, 2.35, 60)
    B = np.column_stack([pw_curve(E) for E in E_grid])             # (58, nE)
    B = B / B.max(axis=0, keepdims=True)                          # unit-peak basis
    c, resnorm = nnls(B, obs)
    fit = B @ c
    ss_res = float(((fit-obs)**2).sum()); ss_tot = float(((obs-obs.mean())**2).sum())
    R2 = 1 - ss_res/ss_tot
    Tp = np.array([CENTERS[int(np.argmax(B[:, i]))] for i in range(len(E_grid))])
    print(f"Nnls fit: R^2 = {R2:.3f}   (residual norm {resnorm:.3f})")
    fit_lo = CENTERS[:CENTERS.searchsorted(690)][int(np.argmax(fit[:CENTERS.searchsorted(690)]))]
    fit_hi = CENTERS[CENTERS.searchsorted(690):][int(np.argmax(fit[CENTERS.searchsorted(690):]))]
    print(f"fit peaks: low {fit_lo:.0f} K (real 590), high {fit_hi:.0f} K (real 750)")
    # dominant de-trapping energies (where the spectrum has mass)
    mass = c / max(c.sum(), 1e-30)
    print("\ndominant de-trapping energies (fit weight > 3%):")
    for i in np.argsort(mass)[::-1]:
        if mass[i] < 0.03: break
        # candidate (n,m) vacancy/H cells with this de-trapping energy (degenerate)
        cands = [f"Vac{n}H{m}" for n in range(1,16) for m in range(1, physics.max_H(n)+1)
                 if physics.has_binding_H(n,m) and abs(physics.detrap_energy(n,m)-E_grid[i]) < 0.03][:4]
        print(f"  E={E_grid[i]:.2f} eV (peak {Tp[i]:.0f} K, weight {mass[i]*100:4.1f}%)  ~ {', '.join(cands) or '(no tabulated cell)'}")
    # plot
    os.makedirs("artifacts", exist_ok=True)
    plt.figure(figsize=(11,4))
    plt.subplot(1,2,1)
    plt.plot(CENTERS, obs, "k-", lw=2.4, label="real (Fig.10b)")
    plt.plot(CENTERS, fit, "C0--", lw=2, label=f"continuous-spectrum fit (R^2={R2:.2f})")
    for i in np.argsort(c)[::-1][:6]:
        if c[i] > 0: plt.plot(CENTERS, c[i]*B[:,i], color="C1", alpha=0.35, lw=1)
    plt.axvline(590, ls=":", c="gray"); plt.axvline(750, ls=":", c="gray")
    plt.xlabel("T (K)"); plt.ylabel("normalised rate"); plt.legend(); plt.title("TDS fit")
    plt.subplot(1,2,2)
    plt.bar(E_grid, c, width=(E_grid[1]-E_grid[0])*0.9, color="C0")
    plt.xlabel("de-trapping energy E (eV)"); plt.ylabel("fit concentration"); plt.title("inferred de-trapping-energy spectrum")
    plt.tight_layout(); plt.savefig("artifacts/p5_tds_fit.png", dpi=130)
    print("\nplot -> artifacts/p5_tds_fit.png")


if __name__ == "__main__":
    main()
