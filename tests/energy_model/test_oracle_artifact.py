# tests/energy_model/test_oracle_artifact.py
import os
import numpy as np
import pytest

ART = os.path.join("artifacts", "p7_oracle_calibration.npz")

@pytest.mark.skipif(not os.path.exists(ART), reason="run scripts/p7_calibrate_oracle.py first")
def test_artifact_is_fresh_and_reports_real_rmse():
    from scripts.p7_calibrate_oracle import code_fingerprint
    d = np.load(ART, allow_pickle=True)
    assert str(d["code_fingerprint"]) == code_fingerprint(), "stale artifact: re-run p7_calibrate_oracle.py"
    assert np.isfinite(float(d["rmse"]))
    # quality gate: a poor oracle should stop the pipeline rather than be carried forward.
    assert float(d["rmse"]) < 0.10, f"oracle RMSE {float(d['rmse']):.3f} eV exceeds 0.10 eV gate"
