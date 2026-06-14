import math
from okmc_reverse.forward.protocol import Stage, Protocol

def test_ramp_temperature():
    s = Stage(kind="ramp", duration_s=100.0, T_start=300.0, T_end=400.0, beta=1.0, flux=0.0, meta={})
    assert math.isclose(s.temperature(0.0), 300.0)
    assert math.isclose(s.temperature(50.0), 350.0)
    assert math.isclose(s.temperature(100.0), 400.0)

def test_hold_temperature_constant():
    s = Stage(kind="load", duration_s=60.0, T_start=450.0, T_end=450.0, beta=0.0, flux=1e18, meta={})
    assert math.isclose(s.temperature(0.0), 450.0)
    assert math.isclose(s.temperature(60.0), 450.0)

def test_protocol_holds_ordered_stages():
    p = Protocol(stages=[
        Stage("load", 60.0, 450.0, 450.0, 0.0, 1e18, {}),
        Stage("ramp", 100.0, 450.0, 1000.0, 5.5, 0.0, {}),
    ])
    assert [st.kind for st in p.stages] == ["load", "ramp"]
