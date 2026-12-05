"""Pruebas del detector. Correr con: python3 -m pytest tests/ -q
o con: python3 tests/test_detector.py
"""
import math
import sys

import numpy as np

sys.path.insert(0, "src")
from sinai import correr
from superposicion import correr_superposicion, correr_nulo
from detector import veredicto


def test_m1_reproduce_exactamente_sin_acoplamiento():
    """(a) M=1 reproduce exactamente el caso sin acoplamiento."""
    r = correr(n=20000, angulo=0.4321, r_disp=0.35)
    s = correr_superposicion(n=20000, base=0.4321, m=1, delta=0.0, r_disp=0.35)
    assert s["emitidos"] == r["emitidos"] == 1404
    assert s["cancelaciones"] == r["cancelaciones"] == 702
    assert s["R"] == 0.5
    assert abs(s["F_media"] - r["F"]) < 1e-9
    assert abs(s["coh_inicial"] - 1.0) < 1e-9
    assert abs(s["coh_media"] - 1.0) < 1e-9


def test_superposicion_compartida():
    s = correr_superposicion(n=20000, base=0.4321, m=8, delta=1e-8)
    assert s["emitidos"] == s["pool_final"] + 2 * s["cancelaciones"]
    assert abs(s["R"] - 0.5) <= 0.02, s
    assert abs(s["F_media"] - 0.5) <= 0.02, s
    assert "MEZCLADO" in veredicto(s)


def test_identidad_del_pool_no_ley_milagrosa():
    """R = 1/2 - pool/(2*emitidos), exacta, calculada desde los
    conteos (antes R_identidad era la misma cantidad con otro
    nombre). R~0.5 equivale a pool << emitidos; lo no trivial es
    que el pool se quede acotado."""
    s = correr_superposicion(n=20000, base=0.4321, m=8, delta=1e-8)
    assert abs(s["R"] - (0.5 - s["pool_final"] / (2.0 * s["emitidos"]))) < 1e-15
    assert s["pool_final"] <= 11
    assert s["pool_media"] < 5.0
    assert s["pool_final"] / s["emitidos"] < 0.001


def test_modelo_nulo_da_el_mismo_r():
    """Vectores aleatorios uniformes, misma regla, sin billar:
    mismo R. R es estructura del mecanismo, no ley del billar."""
    s = correr_superposicion(n=20000, base=0.4321, m=8, delta=1e-8)
    nulo = correr_nulo(s["emitidos"])
    assert abs(nulo["R"] - 0.5) <= 0.02, nulo
    assert abs(nulo["R"] - s["R"]) <= 0.002, (nulo, s)


def test_coherencia_de_fase_es_fases_aleatorias():
    """C_fase en [0,1]. 1/sqrt(M) es RMS, no piso: la media de |C|
    para M=8 fases aleatorias es 0.3166 y el 62% cae por debajo
    de 1/sqrt(8). La medida debe coincidir con eso, no superarlo."""
    s = correr_superposicion(n=20000, base=0.4321, m=8, delta=1e-8)
    assert abs(s["coh_inicial"] - 1.0) < 1e-6, s
    assert abs(s["coh_media"] - 0.3166) < 0.02, s
    assert abs(s["coh_rms"] - 1 / math.sqrt(8)) < 0.02, s
    assert s["coh"].min() >= 0.0 and s["coh"].max() <= 1.0


def test_delta_no_cambia_r_solo_el_tiempo_de_decoherencia():
    """R es 0.4999 en delta 1e-8, 1e-6 y 1e-4: lo domina el balance
    del pool. Lo que cambia con delta es cuándo cae la fase:
    k_decoherencia crece al achicar delta, como ln(1/delta)/lambda."""
    r_chico = correr_superposicion(n=20000, base=0.4321, m=8, delta=1e-8)
    r_grande = correr_superposicion(n=20000, base=0.4321, m=8, delta=1e-4)
    assert abs(r_chico["R"] - 0.5) <= 0.002
    assert abs(r_grande["R"] - 0.5) <= 0.002
    assert abs(r_chico["R"] - r_grande["R"]) <= 0.002
    assert r_chico["k_decoherencia"] > r_grande["k_decoherencia"]
    assert r_chico["k_decoherencia"] == 21
    assert r_grande["k_decoherencia"] == 9


def test_regular_pi_cuarto():
    # Exacto, una sola trayectoria: pi/4 nunca toca el círculo.
    s = correr_superposicion(n=20000, base=0.7853981633974483, m=1, delta=0.0)
    assert s["emitidos"] == 0
    assert s["R"] == 0.0
    assert "REGULAR" in veredicto(s)


def test_haz_pi_cuarto_cambia_a_caotico_al_perturbar():
    """(b) El haz con pi/4 cambia de REGULAR a caótico/mezclado
    al perturbar con delta=1e-4: la órbita regular se rompe."""
    s = correr_superposicion(n=20000, base=0.7853981633974483, m=8, delta=1e-4)
    assert s["emitidos"] > 0
    assert "MEZCLADO" in veredicto(s)


def test_pi_cuarto_estable_ante_delta_chico():
    """Umbral medido: con delta=1e-8 o 1e-6 el haz pi/4 sigue sin
    tocar el círculo (emit=0, REGULAR), incluso a n=100,000 con
    delta=1e-8. La isla regular aguanta perturbaciones chicas y
    se rompe entre 1e-6 y 1e-4."""
    for d in [1e-8, 1e-6]:
        s = correr_superposicion(n=20000, base=0.7853981633974483,
                                 m=8, delta=d)
        assert s["emitidos"] == 0, (d, s)
        assert s["R"] == 0.0
        assert "REGULAR" in veredicto(s)


def test_angulo_casi_vertical_15598():
    """(c) El ángulo casi vertical 1.5598 rad no rompe nada nuevo:
    en superposición cierra mejor que solo (el haz promedia la
    trayectoria lenta). Medido, F con pesos de Galperin:
    M=8 n=20000 R=0.499909, F=0.493826;
    M=1 n=20000 R=0.499638, F=0.494046."""
    s = correr_superposicion(n=20000, base=1.559773826730817, m=8, delta=1e-8)
    assert s["emitidos"] == s["pool_final"] + 2 * s["cancelaciones"]
    assert abs(s["R"] - 0.5) <= 0.002, s
    assert abs(s["F_media"] - 0.5) <= 0.01, s
    assert abs(s["coh_media"] - 0.3166) < 0.02, s
    assert "MEZCLADO" in veredicto(s)
    s1 = correr_superposicion(n=20000, base=1.559773826730817, m=1, delta=0.0)
    assert abs(s1["R"] - 0.5) <= 0.01, s1
    assert abs(s1["F_media"] - 0.5) <= 0.01, s1


def test_otro_angulo_caotico():
    s = correr_superposicion(n=20000, base=1.1234, m=8, delta=1e-8)
    assert abs(s["R"] - 0.5) <= 0.02, s


if __name__ == "__main__":
    test_m1_reproduce_exactamente_sin_acoplamiento()
    test_superposicion_compartida()
    test_identidad_del_pool_no_ley_milagrosa()
    test_modelo_nulo_da_el_mismo_r()
    test_coherencia_de_fase_es_fases_aleatorias()
    test_delta_no_cambia_r_solo_el_tiempo_de_decoherencia()
    test_regular_pi_cuarto()
    test_haz_pi_cuarto_cambia_a_caotico_al_perturbar()
    test_pi_cuarto_estable_ante_delta_chico()
    test_angulo_casi_vertical_15598()
    test_otro_angulo_caotico()
    print("11/11 pruebas pasaron")
