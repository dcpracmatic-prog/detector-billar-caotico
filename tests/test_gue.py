"""Pruebas del refuerzo GUE vs Poisson.

Valores medidos 2026-12-05 (ver docs/gue-reinforcement.md, §1), ensamble de 16
ángulos, n=20,000 cada uno, semilla default_rng(12345), M=8,
delta=1e-8, r=0.35, sigma=0.5, umbral 0.05:
- 5,922 ceros, 5,906 espaciados normalizados.
- KS vs Poisson: D=0.0344, p=1.7e-06 (Poisson exacto rechazado).
- KS vs GUE: D=0.2701, p~0 (GUE rechazado de forma aplastante).
- Varianza 0.9957, fracción s<0.2 = 0.1653 (Poisson 0.1813).
- Tasa 18.51 +- 0.24 /1000, IC95 (18.03, 18.98); espaciado medio
  53.80 +- 0.70, IC95 (52.43, 55.17); teoría iid 19.41 / 51.51.
- Bootstrap por bloques L=64: frac s<0.2 IC95 (0.1568, 0.1736),
  var IC95 (0.9104, 1.0744); ruido de remuestreo de la CDF
  (D_vs_emp) p95 = 0.0183, la mitad de D=0.0344.
- Calibración paramétrica Poisson (N=5906): p95 nulo 0.0175,
  p_emp de D=0.0344 es 0.00000 en 2000 réplicas.
- Sensibilidad al umbral: GUE rechazado en a = 0.02..0.10
  (D_gue 0.26-0.30); Poisson exacto NO rechazado en a = 0.02, 0.03
  (p = 0.64, 0.39) y rechazado en a >= 0.05.

Tiempo: el ensamble completo tarda ~50 s y se calcula una sola
vez por proceso (_datos). Los tests sintéticos no necesitan el
billiard y corren en segundos.
"""
import sys

sys.path.insert(0, "../src")
sys.path.insert(0, "src")

import numpy as np

from espiral import correr_espiral
from gue import (ANGULOS, F_gue, F_poisson, bootstrap_bloques,
                 calibracion_poisson, ceros_desde_z, ensamble_z,
                 espaciamientos_crudos_desde_zs,
                 espaciamientos_desde_zs, ic_media_espaciado, ic_tasa,
                 ks_espaciamientos, sensibilidad_umbral)

_DATOS = None


def _datos():
    global _DATOS
    if _DATOS is None:
        zs = ensamble_z(n=20000)
        por_ang, s, n_ceros = espaciamientos_desde_zs(zs, umbral=0.05)
        crudos = espaciamientos_crudos_desde_zs(zs, umbral=0.05)
        _DATOS = (zs, por_ang, s, n_ceros, crudos)
    return _DATOS


def _muestra_wigner(rng, n):
    """Muestras de la Wigner surmise por transformada inversa."""
    g = np.linspace(0, 5, 2001)
    return np.interp(rng.random(n), F_gue(g), g)


# --- Tests rápidos: no necesitan el billar -------------------------

def test_cdf_poisson_y_gue():
    assert abs(F_poisson(0.0) - 0.0) < 1e-12
    assert abs(F_poisson(10.0) - 1.0) < 1e-4
    assert abs(F_gue(0.0) - 0.0) < 1e-12
    assert abs(F_gue(10.0) - 1.0) < 1e-9
    g = np.linspace(0, 5, 501)
    assert np.all(np.diff(F_gue(g)) >= 0)
    assert np.all(np.diff(F_poisson(g)) >= 0)
    # F_gue(1) = 0.533050 (integración numérica independiente).
    assert abs(F_gue(1.0) - 0.533050) < 1e-5


def test_ks_determinista_y_sintetico():
    rng = np.random.default_rng(1)
    exp = rng.exponential(1.0, size=3000)
    r1 = ks_espaciamientos(exp)
    r2 = ks_espaciamientos(exp)
    assert r1 == r2, "KS debe ser determinista"
    # Exponencial: cerca de Poisson, lejos de GUE.
    assert r1["D_pois"] < 0.04 and r1["p_pois"] > 0.01
    assert r1["D_gue"] > 0.2
    wig = _muestra_wigner(np.random.default_rng(2), 3000)
    r3 = ks_espaciamientos(wig)
    # Wigner: cerca de GUE, lejos de Poisson.
    assert r3["D_gue"] < 0.04 and r3["p_gue"] > 0.01
    assert r3["D_pois"] > 0.2


def test_bootstrap_determinista():
    rng = np.random.default_rng(7)
    por_ang = [rng.exponential(1.0, size=300) for _ in range(4)]
    por_ang = [a / a.mean() for a in por_ang]
    b1 = bootstrap_bloques(por_ang, long_bloque=32, n_boot=20,
                           semilla=12345)
    b2 = bootstrap_bloques(por_ang, long_bloque=32, n_boot=20,
                           semilla=12345)
    assert b1 == b2, "bootstrap con la misma semilla debe repetirse"


def test_ceros_desde_z_reproduce_espiral():
    r = correr_espiral(n=20000, base=0.4321, m=8, delta=1e-8,
                       r_disp=0.35, sigma=0.5)
    ks = ceros_desde_z(r["z"], umbral=0.05)
    ref = np.array([c[0] for c in r["ceros"]])
    assert np.array_equal(ks, ref), "ceros_desde_z debe ser idéntico"
    assert len(ks) == 375


# --- Tests del ensamble (se calcula una vez, ~50 s) -----------------

def test_ks_reproduce_valores():
    _, _, s, n_ceros, _ = _datos()
    assert n_ceros == 5922, n_ceros
    assert len(s) == 5906, len(s)
    ks = ks_espaciamientos(s)
    assert abs(ks["D_pois"] - 0.0344) < 0.002, ks
    assert ks["p_pois"] < 1e-4, ks
    assert abs(ks["D_gue"] - 0.2701) < 0.002, ks
    assert ks["p_gue"] < 1e-10, ks
    assert abs(s.var() - 0.9957) < 0.01, s.var()
    assert abs((s < 0.2).mean() - 0.1653) < 0.005


def test_ic_tasa_espaciado():
    _, _, _, n_ceros, crudos = _datos()
    n_choques = 16 * 20000
    it = ic_tasa(n_ceros, n_choques)
    assert abs(it["tasa"] - 18.51) < 0.3, it
    # El IC excluye la teoría iid 19.41 (el déficit es real).
    assert it["ic95"][1] < 19.41, it
    ie = ic_media_espaciado(crudos)
    assert abs(ie["media"] - 53.80) < 0.8, ie
    assert ie["ic95"][0] > 51.51, ie


def test_bootstrap_ic():
    _, por_ang, s, _, _ = _datos()
    ks = ks_espaciamientos(s)
    b = bootstrap_bloques(por_ang, long_bloque=64, n_boot=500,
                          semilla=12345)
    # La fracción s<0.2 excluye el valor Poisson 0.1813.
    assert b["frac_s02"]["ic95"][1] < 0.1813, b["frac_s02"]
    # La varianza contiene 1 (Poisson) y excluye 0.178 (GUE).
    assert b["var"]["ic95"][0] < 1.0 < b["var"]["ic95"][1], b["var"]
    assert b["var"]["ic95"][0] > 0.5, b["var"]
    # D observado ~2 veces el ruido de remuestreo de la CDF.
    assert b["D_vs_emp"]["ic95"][1] < ks["D_pois"], b["D_vs_emp"]
    # El IC de D (pegado al observado) excluye el valor GUE 0.27.
    assert b["D_pois"]["ic95"][1] < 0.20, b["D_pois"]


def test_bootstrap_estable_bloque():
    _, por_ang, _, _, _ = _datos()
    ics = []
    for L in (32, 128):
        b = bootstrap_bloques(por_ang, long_bloque=L, n_boot=200,
                              semilla=999)
        ics.append(b["frac_s02"]["ic95"])
        assert b["frac_s02"]["ic95"][1] < 0.1813
    # Los IC de L=32 y L=128 se solapan (el resultado no depende de L).
    assert ics[0][0] < ics[1][1] and ics[1][0] < ics[0][1], ics


def test_calibracion_poisson():
    _, _, s, _, _ = _datos()
    ks = ks_espaciamientos(s)
    cal = calibracion_poisson(len(s), ks["D_pois"], n_boot=2000,
                              semilla=777)
    assert abs(cal["p95"] - 0.0175) < 0.002, cal
    assert cal["p_emp"] < 0.005, cal


def test_sensibilidad_umbral():
    zs, _, _, _, _ = _datos()
    filas = sensibilidad_umbral(zs)
    assert [f["umbral"] for f in filas] == [0.02, 0.03, 0.05, 0.08, 0.10]
    for f in filas:
        # GUE rechazado en todo el rango.
        assert f["D_gue"] > 0.2, f
        # La tasa medida sigue la teoría iid dentro del 10%.
        assert 0.9 < f["tasa"] / f["tasa_teorica"] < 1.0, f
    # Umbrales bajos: sin potencia para rechazar Poisson exacto.
    assert filas[0]["p_pois"] > 0.05 and filas[1]["p_pois"] > 0.05
    assert filas[0]["D_pois"] < 0.03 and filas[1]["D_pois"] < 0.03
    # Umbral de trabajo: D=0.0344, rechazo débil pero real.
    assert abs(filas[2]["D_pois"] - 0.0344) < 0.002
    # Umbrales altos: la forma se aleja de la exponencial.
    assert filas[3]["D_pois"] > 0.07 and filas[4]["D_pois"] > 0.10
    assert filas[3]["var"] < 0.9 and filas[4]["var"] < 0.9


if __name__ == "__main__":
    test_cdf_poisson_y_gue()
    test_ks_determinista_y_sintetico()
    test_bootstrap_determinista()
    test_ceros_desde_z_reproduce_espiral()
    test_ks_reproduce_valores()
    test_ic_tasa_espaciado()
    test_bootstrap_ic()
    test_bootstrap_estable_bloque()
    test_calibracion_poisson()
    test_sensibilidad_umbral()
    print("10/10 pruebas GUE vs Poisson pasaron")
