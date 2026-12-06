"""Pruebas de la formalización. Correr con: python3 tests/test_formalizacion.py
(o con pytest). Los valores codificados son los medidos en
src/formalizacion.py, con tolerancias que cubren la fluctuación
entre trayectorias (ver docs/formalization.md, §3).
"""
import math
import sys

sys.path.insert(0, "src")
from formalizacion import (
    area_libre,
    autocorrelacion,
    camino_libre_dispersor,
    comparar_casos,
    comparar_lambda_dahlqvist,
    cuerda_media,
    ks_uniforme,
    lambda_dahlqvist,
    lyapunov_benettin,
    p_valor_ks,
    pendiente_separacion,
    tasa_dispersor_geometrica,
    tiempo_correlacion,
    trayectoria_angulos,
    zeta3,
)


def test_geometria_formulas_exactas():
    """Tasa geométrica, área libre, camino libre y cuerda media:
    fórmulas cerradas, valores exactos."""
    assert abs(tasa_dispersor_geometrica(0.35) - 0.2156) < 0.0005
    assert tasa_dispersor_geometrica(0.0) == 0.0
    assert abs(area_libre(0.35) - 3.6152) < 0.001
    assert abs(camino_libre_dispersor(0.35) - 5.1645) < 0.001
    assert abs(cuerda_media(0.35) - 1.1136) < 0.001
    assert abs(tasa_dispersor_geometrica(0.20) - 0.1358) < 0.0005
    assert abs(tasa_dispersor_geometrica(0.45) - 0.2611) < 0.0005


def test_zeta3():
    assert abs(zeta3() - 1.2020569) < 1e-6


def test_dahlqvist_valores():
    """Constante C y lambda del mapa de disco a disco para r = 0.35
    (R' = 0.175). Fórmula asintótica R' -> 0, no valor tabulado."""
    d = lambda_dahlqvist(0.35)
    assert abs(d["C"] - (-0.1284)) < 0.001
    assert abs(d["lambda_mapa"] - 3.3576) < 0.01
    assert abs(d["r_prima"] - 0.175) < 1e-12


def test_tasa_medida_contra_geometrica():
    """La tasa medida en una trayectoria (n = 20000) está a 0.01 de
    la predicción geométrica en los tres radios. La media del
    ensamble de 16 ángulos está a menos de 0.001."""
    for r in (0.20, 0.35, 0.45):
        tr = trayectoria_angulos(0.4321, n=20000, r_disp=r)
        assert abs(tr["tasa_dispersor"] - tasa_dispersor_geometrica(r)) < 0.01, r


def test_benettin_caotico():
    """lambda ~ 0.75 por choque en los ángulos caóticos (medido
    0.7475 en 0.4321 y 0.7539 en 1.5598, n = 5000)."""
    lam, _ = lyapunov_benettin(0.4321, n=5000)
    assert 0.65 < lam < 0.85, lam
    lam2, _ = lyapunov_benettin(1.559773826730817, n=5000)
    assert 0.65 < lam2 < 0.85, lam2


def test_benettin_regular_pi_cuarto():
    """pi/4 es periódico: lambda ~ 0. Piso de ruido del método 0.0018."""
    lam, _ = lyapunov_benettin(math.pi / 4, n=5000)
    assert lam < 0.05, lam


def test_pendiente_separacion_coincide_con_benettin():
    """La divergencia directa (pendiente log k = 1..26, medida 0.7665)
    coincide con el lambda de Benettin (0.7475) dentro de 0.05."""
    sep = pendiente_separacion(0.4321)
    assert abs(sep["pendiente"] - 0.7665) < 0.08, sep
    assert sep["r2"] > 0.95, sep
    lam, _ = lyapunov_benettin(0.4321, n=5000)
    assert abs(sep["pendiente"] - lam) < 0.05, (sep, lam)


def test_ks_uniforme_caotico():
    """El ángulo de la velocidad es uniforme en caos (n = 20000):
    D medido 0.0093, p ~ 0.06. No se rechaza la uniformidad."""
    tr = trayectoria_angulos(0.4321, n=20000)
    d, p = ks_uniforme(tr["phis"])
    assert d < 0.02, d
    assert p > 0.01, p


def test_ks_uniforme_regular_pi_cuarto():
    """pi/4 tiene solo 4 ángulos: D = 0.125 exacto, p ~ 0. La
    uniformidad se rechaza de forma aplastante. Y sin embargo
    E[cos^2] = 0.5 exacto: F = 0.5 no distingue regular de caótico."""
    tr = trayectoria_angulos(math.pi / 4, n=20000)
    d, p = ks_uniforme(tr["phis"])
    assert abs(d - 0.125) < 0.002, d
    assert p < 1e-6, p
    assert len(set(round(float(x), 6) for x in tr["phis"])) == 4
    assert abs(tr["e_cos2"] - 0.5) < 1e-9, tr["e_cos2"]


def test_e_cos2_cerca_de_medio_en_caos():
    """E[cos^2] = 1/2 exacto para ángulo uniforme; medido 0.5104
    (0.4321) y 0.4940 (1.5598) a n = 20000."""
    for a in (0.4321, 1.559773826730817):
        tr = trayectoria_angulos(a, n=20000)
        assert abs(tr["e_cos2"] - 0.5) < 0.02, (a, tr["e_cos2"])


def test_correlacion_decae_en_un_choque():
    """C_vx(1) < 0 (medido -0.344) y el primer lag bajo 1/e es el 1."""
    tr = trayectoria_angulos(0.4321, n=20000)
    import numpy as np
    vx = np.sqrt(tr["ex"]) * np.sign(np.cos(tr["phis"]))
    c = autocorrelacion(vx, maxlag=10)
    assert c[1] < 0, c[1]
    tc = tiempo_correlacion(c)
    assert tc["primer_lag_bajo_1e"] == 1, tc


def test_p_valor_ks_contra_scipy():
    """El p-valor KS propio coincide con scipy (si está instalado)."""
    try:
        from scipy.stats import kstwobign
    except ImportError:
        return
    for d, n in [(0.0093, 20000), (0.05, 1000), (0.02, 500), (0.125, 20000)]:
        lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
        assert abs(p_valor_ks(d, n) - float(kstwobign.sf(lam))) < 0.005, (d, n)


def test_dahlqvist_contra_benettin():
    """lambda por retorno al disco (Benettin / tasa geométrica) contra
    la fórmula asintótica de Dahlqvist: diferencia relativa 3.3%,
    dentro de 0.05 aunque R' = 0.175 no es pequeño."""
    lam, _ = lyapunov_benettin(0.4321, n=5000)
    d = comparar_lambda_dahlqvist(0.35, lam, tasa_dispersor_geometrica(0.35))
    assert abs(d["diferencia_relativa"]) < 0.05, d
    assert abs(d["lambda_mapa_dahlqvist"] - 3.3576) < 0.01


def test_comparar_casos_coincide():
    """Detector y referencias coinciden en los tres casos (n = 10000):
    pi/4 REGULAR en ambos; 0.4321 y 1.5598 CAÓTICO Y MEZCLADO en ambos."""
    casos = comparar_casos(n=10000)
    assert len(casos) == 3
    for c in casos:
        assert c["coincide"], c
    assert casos[0]["detector"] == "REGULAR"
    assert casos[0]["referencia"] == "REGULAR"
    assert casos[1]["detector"] == "CAÓTICO Y MEZCLADO"
    assert casos[2]["detector"] == "CAÓTICO Y MEZCLADO"


if __name__ == "__main__":
    test_geometria_formulas_exactas()
    test_zeta3()
    test_dahlqvist_valores()
    test_tasa_medida_contra_geometrica()
    test_benettin_caotico()
    test_benettin_regular_pi_cuarto()
    test_pendiente_separacion_coincide_con_benettin()
    test_ks_uniforme_caotico()
    test_ks_uniforme_regular_pi_cuarto()
    test_e_cos2_cerca_de_medio_en_caos()
    test_correlacion_decae_en_un_choque()
    test_p_valor_ks_contra_scipy()
    test_dahlqvist_contra_benettin()
    test_comparar_casos_coincide()
    print("14/14 pruebas pasaron")
