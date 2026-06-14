# tests/energy_model/test_calibrate.py
import numpy as np
from okmc_reverse.energy_model import calibrate as CAL
from okmc_reverse.energy_model import site_model as SM

def test_load_dft_table_shape():
    tab = CAL.load_dft_table()
    # 253 incremental entries spanning n = 1..15
    assert len(tab) == 253
    assert {n for (n, m) in tab} == set(range(1, 16))
    # the published first-H-to-monovacancy anchor
    assert abs(tab[(1, 1)] - 1.369) < 1e-9

def test_calibration_recovers_a_planted_param_set():
    # synthetic self-consistency: generate labels from known params, recover them
    truth = SM.OracleParams(c0=1.5, c1=-0.7, c2=-0.05, c3=0.1, c4=0.25, c5=0.03)
    keys = [(n, m) for n in range(2, 10) for m in range(1, 6)]
    synth = {}
    for (n, m) in keys:
        cl = CAL.ground_state_geometry(n)
        synth[(n, m)] = float(SM.incremental_binding(cl, m, truth)[-1])
    fit = CAL.calibrate(table=synth, seed=0)
    # predictions reproduce the synthetic labels to high accuracy
    assert fit["rmse"] < 1e-6

def test_real_calibration_reports_rmse_and_residual_trend():
    fit = CAL.calibrate(seed=0)                  # real 253-entry table
    assert "rmse" in fit and "params" in fit and "residual_slope_n" in fit
    assert np.isfinite(fit["rmse"])
    # sanity: the validated model fits the real data near the design gate
    assert fit["rmse"] < 0.12
