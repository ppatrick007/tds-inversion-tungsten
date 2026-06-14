import math
import pytest
from okmc_reverse.forward import constants as C
from okmc_reverse.forward import physics as P

def test_constants_values():
    assert abs(C.KB_EV - 8.617333262e-5) < 1e-12
    assert C.THZ == 1.0e12

def test_binding_energy_vac_anchors():
    assert abs(P.binding_energy_vac(2) - (-0.12)) < 1e-9
    assert abs(P.binding_energy_vac(6) - 1.88) < 1e-9
    assert abs(P.binding_energy_vac(8) - 1.39) < 1e-9

def test_attempt_freq_detrap_law():
    # At E_b = 1.8 eV: (-14.42*1.8 + 34.58) = 8.624 THz
    assert abs(P.attempt_freq_detrap(1.8) - 8.624e12) < 1e9
    # Monotonically decreasing in E_b
    assert P.attempt_freq_detrap(1.6) > P.attempt_freq_detrap(2.0)
    # Floor: never returns <= 0 even for large E_b
    assert P.attempt_freq_detrap(3.0) > 0.0

def test_arrhenius_rate():
    r = P.arrhenius_rate(1.0e13, 1.0, 1000.0)
    assert abs(r - 1.0e13 * math.exp(-1.0 / (8.617333262e-5 * 1000.0))) < 1.0

def test_binding_energy_H_anchors():
    assert abs(P.binding_energy_H(1, 1) - 1.369) < 1e-9
    assert abs(P.binding_energy_H(1, 6) - 0.813) < 1e-9
    assert abs(P.binding_energy_H(1, 11) - (-0.05)) < 1e-9
    assert abs(P.binding_energy_H(15, 1) - 1.627) < 1e-9
    assert abs(P.binding_energy_H(10, 1) - 1.786) < 1e-9

def test_binding_energy_H_absent_raises():
    assert P.has_binding_H(1, 1) is True
    assert P.has_binding_H(2, 9) is False     # Vac2 column has no m=9 entry in S4
    with pytest.raises(KeyError):
        P.binding_energy_H(2, 9)

def test_detrap_energy():
    assert abs(P.detrap_energy(1, 1) - (1.369 + 0.21)) < 1e-9
    assert abs(P.detrap_energy(15, 1) - (1.627 + 0.21)) < 1e-9

def test_max_H():
    assert P.max_H(1) == 12     # Vac1 has m=1..12 in the m<=12 block
    assert P.max_H(2) == 8      # Vac2 stops at m=8 in S4
    assert P.max_H(15) >= 12

def test_h_diffusivity():
    import math
    T = 600.0
    expected = P.H_D0_UM2_S * math.exp(-P.EH_MIGRATION / (8.617333262e-5 * T))
    assert abs(P.h_diffusivity(T) - expected) / expected < 1e-12
    assert P.h_diffusivity(800) > P.h_diffusivity(400)  # increases with T

def test_vacancy_attempt_freq_decays_with_size():
    assert abs(P.vacancy_attempt_freq(1) - 6.0e12) < 1.0
    assert abs(P.vacancy_attempt_freq(2) - 6.0e12 * 1000.0**(-1)) < 1.0
    assert P.vacancy_attempt_freq(3) < P.vacancy_attempt_freq(2)

def test_vacancy_migration_rate():
    import math
    r = P.vacancy_migration_rate(1, 700.0)
    expected = 6.0e12 * math.exp(-1.66 / (8.617333262e-5 * 700.0))
    assert abs(r - expected) / expected < 1e-9
    assert P.vacancy_migration_rate(1, 800.0) > P.vacancy_migration_rate(1, 600.0)

def test_lattice_constant():
    assert abs(P.A0_NM - 0.3173) < 1e-9

def test_redhead_peak_temperature():
    # higher de-trap energy -> higher peak; higher heating rate -> higher peak
    Tp = P.redhead_peak_temperature(1.92, 9.9e12, 3.0/60.0)
    assert 400.0 < Tp < 900.0
    assert P.redhead_peak_temperature(2.2, 9.9e12, 3.0/60.0) > Tp        # E up -> Tp up
    assert P.redhead_peak_temperature(1.92, 9.9e12, 1.0) > Tp            # beta up -> Tp up
    # satisfies the implicit Redhead equation
    import math
    E, nu, beta = 1.92, 9.9e12, 3.0/60.0
    kT = 8.617333262e-5 * Tp
    lhs = E / (8.617333262e-5 * Tp * Tp)
    rhs = (nu / beta) * math.exp(-E / kT)
    assert abs(lhs - rhs) / rhs < 1e-3
