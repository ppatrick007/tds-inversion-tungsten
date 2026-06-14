import numpy as np
from okmc_reverse.config.parameterization import THETA_NAMES, THETA_BOUNDS, sample_prior
from okmc_reverse.config.parameterization import theta_to_config, AREA_NM2, _RHO_W_NM3
from okmc_reverse.compare import cd_tds
from okmc_reverse.forward import physics

# theta order: [log10_C_small, size_small, fill_small, log10_C_large, size_large, fill_large, depth]


def test_theta_dims_and_bounds():
    assert len(THETA_NAMES) == 7
    rng = np.random.default_rng(0)
    for _ in range(200):
        th = sample_prior(rng)
        assert th.shape == (7,)
        for v, name in zip(th, THETA_NAMES):
            lo, hi = THETA_BOUNDS[name]
            assert lo <= v <= hi


def test_sample_prior_deterministic():
    a = sample_prior(np.random.default_rng(7))
    b = sample_prior(np.random.default_rng(7))
    assert np.allclose(a, b)


def test_theta_to_config_valid_and_caps():
    th = np.array([-3.0, 2.0, 1.0, -3.5, 12.0, 1.0, 600.0])
    cfg = theta_to_config(th)
    assert cfg.depth_nm == 600.0 and cfg.area_nm2 == AREA_NM2
    for s in cfg.clusters:
        assert 1 <= s.n <= 15 and s.count > 0
        assert 0 <= s.m <= physics.max_H(s.n)                 # H capped by DFT max
        assert s.m == 0 or physics.has_binding_H(s.n, s.m)    # (n,m) tabulated


def test_theta_to_config_two_separated_populations():
    cfg = theta_to_config(np.array([-3.0, 2.0, 1.0, -3.0, 12.0, 1.0, 600.0]))
    sizes = sorted(s.n for s in cfg.clusters)
    assert len(sizes) == 2 and sizes[0] <= 4 and sizes[1] >= 5   # a small + a large population


def test_theta_to_config_conserves_vacancy_budget():
    th = np.array([-3.0, 2.0, 1.0, -3.3, 12.0, 1.0, 800.0])
    cfg = theta_to_config(th)
    target = ((10.0 ** -3.0) + (10.0 ** -3.3)) * AREA_NM2 * 800.0 * _RHO_W_NM3
    built = sum(s.count * s.n for s in cfg.clusters)
    assert abs(built - target) / target < 0.05               # rounding only


def test_theta_to_config_varies_with_theta():
    c1 = theta_to_config(np.array([-3.0, 2.0, 1.0, -3.0, 6.0, 1.0, 500.0]))
    c2 = theta_to_config(np.array([-3.0, 2.0, 1.0, -3.0, 14.0, 1.0, 500.0]))
    assert max(s.n for s in c2.clusters) > max(s.n for s in c1.clusters)   # bigger size_large


def test_two_population_theta_can_be_bimodal():
    # equal C_small/C_large with Vac1 + Vac12 balances H -> a bimodal TDS (the whole point)
    th = np.array([-3.0, 1.0, 1.0, -3.0, 12.0, 1.0, 600.0])
    edges = np.arange(300.0, 1001.0, 12.0)
    _, r = cd_tds(theta_to_config(th), beta=3.0 / 60.0, T_edges=edges)
    peaks = [i for i in range(1, len(r) - 1)
             if r[i] > r[i - 1] and r[i] >= r[i + 1] and r[i] > 0.2 * r.max()]
    assert len(peaks) >= 2
