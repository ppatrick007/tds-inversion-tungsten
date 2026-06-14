# okmc_reverse/forward/cd.py
"""1D depth-resolved cluster-dynamics forward model (Tier-1, faithful energetics)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix

from . import physics as physics


@dataclass
class Grid:
    length_um: float
    n_points: int

    @property
    def dz(self) -> float:
        return self.length_um / (self.n_points - 1)

    @property
    def z(self) -> np.ndarray:
        return np.linspace(0.0, self.length_um, self.n_points)


@dataclass
class Trap:
    n: int            # vacancy cluster size
    m: int            # H occupancy site index (the m-th H)
    density_um3: float  # site density (µm^-3)


@dataclass
class EnergyTrap:
    """A trap specified by explicit de-trapping energy + attempt frequency.

    Unlike Trap (which looks up edet/nu from the discrete (n,m) energetics), an
    EnergyTrap supplies the de-trapping energy and pre-factor directly, so the CD
    forward can be driven by a continuous energy spectrum (no (n,m) quantization).
    The rest of solve_stage (trapping/de-trapping/diffusion/surface/jacobian) is
    unchanged — it already operates only on the edet/nu/density arrays. For an
    explicit energy, the corresponding binding energy is edet - EH_MIGRATION, so
    nu = physics.attempt_freq_detrap(edet - EH_MIGRATION).
    """
    edet: float       # H de-trapping energy (eV)
    nu: float         # de-trapping attempt frequency (Hz)
    density_um3: float  # site density (µm^-3)


def _laplacian_absorbing_top(c: np.ndarray, dz: float) -> np.ndarray:
    """Second derivative with c[0]=0 (absorbing) and zero-flux bottom."""
    lap = np.zeros_like(c)
    lap[1:-1] = (c[2:] - 2.0 * c[1:-1] + c[:-2]) / dz**2
    # bottom node (reflective): mirror neighbour
    lap[-1] = (2.0 * c[-2] - 2.0 * c[-1]) / dz**2
    # top node is pinned to 0 by the caller each step
    return lap


def diffuse_only(grid: Grid, c0: np.ndarray, D: float, duration_s: float, n_out: int = 20):
    """Pure diffusion of mobile H with absorbing top surface. Returns (t, c_history)."""
    dz = grid.dz

    def rhs(_t, c):
        c = c.copy()
        c[0] = 0.0  # absorbing surface
        dc = D * _laplacian_absorbing_top(c, dz)
        dc[0] = 0.0
        return dc

    t_eval = np.linspace(0.0, duration_s, n_out)
    sol = solve_ivp(rhs, (0.0, duration_s), c0.copy(), method="BDF", t_eval=t_eval,
                    atol=1e-10, rtol=1e-7)
    return sol.t, sol.y.T


CAPTURE_LENGTH_UM: float = 1.0e-4  # λ for diffusion-limited trapping rate D/λ²


@dataclass
class CDResult:
    T: np.ndarray
    flux: np.ndarray            # surface desorption rate (H per µm² per s, areal)
    time_s: np.ndarray
    state_final: np.ndarray
    desorbed: np.ndarray        # cumulative areal desorption (H/µm²), exact ODE integral


def _unpack(y: np.ndarray, nz: int, k: int):
    # State layout: [mobile (nz), trapped (k*nz), cumulative_desorbed (1)].
    arr = y[: (1 + k) * nz].reshape(1 + k, nz)
    return arr[0], arr[1:]   # mobile, trapped[k, nz]


def _source_rate(stage) -> float:
    """Uniform volumetric mobile-H source rate (µm^-3 s^-1) during a stage."""
    return float(stage.meta.get("source_um3_s", 0.0))


def trap_jac_sparsity(nz: int, k: int):
    """Sparsity pattern of the solve_stage Jacobian for BDF.

    State layout [mobile(nz), trapped(k*nz), desorbed(1)]. Couplings are local:
    mobile node j <-> its diffusion neighbours and the k trap levels at j; each trap
    level i at j <-> only mobile at j and itself; desorbed <- mobile. Supplying this
    pattern lets BDF estimate the Jacobian with grouped finite differences instead of
    a dense (1+k)*nz square, a large speed-up at high trap counts (identical ODE)."""
    N = (1 + k) * nz + 1
    S = lil_matrix((N, N))
    for j in range(nz):
        for jj in (j - 1, j, j + 1):
            if 0 <= jj < nz:
                S[j, jj] = 1
        for i in range(k):
            t = nz + i * nz + j
            S[j, t] = 1
            S[t, j] = 1
            S[t, t] = 1
        S[N - 1, j] = 1
    return S.tocsr()


def solve_stage(traps, grid: Grid, stage, *, y0=None,
                c_trap_init=None, c_mobile_init: float = 0.0,
                capture_length_um: float = CAPTURE_LENGTH_UM,
                atol: float = 1e-6, rtol: float = 1e-6, n_out: int = 400,
                jac_sparsity=None) -> CDResult:
    nz, dz, k = grid.n_points, grid.dz, len(traps)
    densities = np.array([t.density_um3 for t in traps])
    # Build edet/nu per trap: a (n,m) Trap looks them up from the discrete energetics;
    # an EnergyTrap supplies them directly (continuous-energy path). eb is only an
    # intermediate to derive nu, so it is not retained — everything downstream uses
    # exactly the edet/nu/densities arrays, identically for both trap kinds.
    edet = np.array([
        t.edet if isinstance(t, EnergyTrap) else physics.detrap_energy(t.n, t.m)
        for t in traps
    ])
    nu = np.array([
        t.nu if isinstance(t, EnergyTrap)
        else physics.attempt_freq_detrap(physics.binding_energy_H(t.n, t.m))
        for t in traps
    ])
    source = _source_rate(stage)

    if y0 is None:
        mobile0 = np.full(nz, c_mobile_init)
        trapped0 = np.zeros((k, nz))
        if c_trap_init is not None:
            for i, c in enumerate(c_trap_init):
                trapped0[i, :] = c
        # Trailing scalar tracks cumulative areal desorption (starts at 0).
        y0 = np.concatenate([mobile0, trapped0.reshape(-1), [0.0]])
    else:
        # Threaded state from a previous stage carries no desorption history;
        # reset the cumulative-desorption accumulator to 0 for this stage.
        y0 = np.concatenate([np.asarray(y0)[: (1 + k) * nz], [0.0]])

    def surface_flux(mobile, T):
        # absorbing surface: flux = D * gradient at z=0 (areal rate, H/µm²/s)
        D = physics.h_diffusivity(T)
        return max(D * (mobile[1] - 0.0) / dz, 0.0)

    def rhs(t, y):
        T = stage.temperature(t)
        D = physics.h_diffusivity(T)
        mobile, trapped = _unpack(y, nz, k)
        mobile = mobile.copy(); mobile[0] = 0.0
        dmob = D * _laplacian_absorbing_top(mobile, dz)
        k_trap = D / capture_length_um**2
        # Vectorised over the k trap levels (identical arithmetic to the per-trap loop;
        # removes the Python loop so the RHS cost is O(k*nz) array ops, not k calls).
        if k:
            free_sites = np.maximum(densities[:, None] - trapped, 0.0)        # (k, nz)
            trap_rate = k_trap * mobile[None, :] * free_sites / densities[:, None]
            detrap_rate = (nu * np.exp(-edet / physics.KB_EV_T(T)))[:, None] * trapped
            dtrap = trap_rate - detrap_rate
            dmob += (detrap_rate - trap_rate).sum(axis=0)
        else:
            dtrap = np.zeros((k, nz))
        dmob[1:] += source   # uniform volumetric loading (interior nodes)
        dmob[0] = 0.0
        # Integrate the surface-desorption flux within the solver so the cumulative
        # desorbed inventory is exact (adaptive-step) even when a sub-ns startup
        # transient is unresolved by the coarse t_eval output grid.
        ddesorbed = surface_flux(mobile, T)
        return np.concatenate([dmob, dtrap.reshape(-1), [ddesorbed]])

    t_eval = np.linspace(0.0, stage.duration_s, n_out)
    sol = solve_ivp(rhs, (0.0, stage.duration_s), y0, method="BDF",
                    t_eval=t_eval, atol=atol, rtol=rtol, jac_sparsity=jac_sparsity)
    Ts = np.array([stage.temperature(t) for t in sol.t])
    flux = np.array([surface_flux(_unpack(sol.y[:, j], nz, k)[0], Ts[j])
                     for j in range(sol.y.shape[1])])
    desorbed = sol.y[-1, :]
    return CDResult(T=Ts, flux=flux, time_s=sol.t,
                    state_final=sol.y[:-1, -1], desorbed=desorbed)


def tds_from_results(results) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate per-stage (T, flux) into a single TDS curve (temperature-sorted)."""
    T = np.concatenate([r.T for r in results])
    flux = np.concatenate([r.flux for r in results])
    order = np.argsort(T)
    return T[order], flux[order]


def solve_protocol(traps, grid: Grid, protocol, *, c_mobile_init: float = 0.0,
                   atol: float = 1e-6, rtol: float = 1e-6, n_out: int = 400):
    results = []
    y0 = None
    for i, stage in enumerate(protocol.stages):
        res = solve_stage(traps, grid, stage,
                          y0=y0,
                          c_mobile_init=(c_mobile_init if i == 0 else 0.0),
                          atol=atol, rtol=rtol, n_out=n_out)
        results.append(res)
        y0 = res.state_final   # thread state forward (stateful multi-stage)
    return results
