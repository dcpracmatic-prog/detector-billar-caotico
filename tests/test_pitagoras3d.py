"""Pruebas de Pitágoras 3D (tiempo, radio, fase) — versión reformulada.

Clasificación (ver docstring de src/pitagoras3d.py):
- INDEPENDIENTE: las tres correlaciones por pares y los tres std
  marginales (estos últimos son chequeos de predicciones ya conocidas,
  no descubrimientos).
- DERIVADO: D3 y su CV, el control remezclado y las medias
  condicionales. Se prueban solo como resúmenes derivados.

Medido 2026-12-05 (n=20,000, 16 ángulos, 5,906 pares):
- std Δk 0.9978 (predicho 1, espaciados exponenciales),
  std Δr 0.7472 (predicho 0.7475, ley de Rayleigh + mínimo local),
  std Δθ 0.5785 (predicho 1/sqrt(3) = 0.5774, uniforme en [0,pi]).
- Correlaciones: Δk-Δr 0.0064, Δk-Δθ 0.0100, Δr-Δθ -0.0014;
  SE = 1/sqrt(5903) = 0.0130. Umbral 0.06 = 4.6 SE.
- D3 media 2.0071, CV 0.4621, remezclado 0.4615 ± 0.0022 (+0.24 sigmas).

Ojo de diseño: las correlaciones por ángulo con ~180 pares fluctúan
hasta ±0.17 por puro ruido muestral (SE ~ 1/sqrt(N)). Por eso los
tests agrupan los 16 ángulos (5,906 pares, SE 0.0130) y NUNCA afirman
nada por ángulo. La recolección tarda ~30 s; es el ensamble de
referencia, no un atajo.
"""
import sys

sys.path.insert(0, "../src")
sys.path.insert(0, "src")

import numpy as np

from espiral import correr_espiral
from gue import ANGULOS
from pitagoras3d import pares_3d, correlacion, analizar_3d

_DATOS = None


def _datos():
    global _DATOS
    if _DATOS is None:
        DK, DR, DT = [], [], []
        for ang in ANGULOS:
            r = correr_espiral(n=20000, base=ang, m=8, delta=1e-8,
                               r_disp=0.35, sigma=0.5)
            dk, dr, dtheta = pares_3d(r)
            DK.append(dk / dk.mean())
            DR.append(dr / dr.mean())
            DT.append(dtheta / dtheta.mean())
        _DATOS = (np.concatenate(DK), np.concatenate(DR),
                  np.concatenate(DT))
    return _DATOS


def test_correlaciones_por_pares():
    """INDEPENDIENTE: las tres correlaciones son la evidencia del test.

    Agrupando los 16 ángulos (5,906 pares, SE 0.0130), las tres deben
    ser cero dentro del error. Umbral 0.06 = 4.6 SE.
    """
    dk, dr, dt = _datos()
    assert len(dk) == 5906, len(dk)
    assert abs(correlacion(dk, dr)) < 0.06, correlacion(dk, dr)
    assert abs(correlacion(dk, dt)) < 0.06, correlacion(dk, dt)
    assert abs(correlacion(dr, dt)) < 0.06, correlacion(dr, dt)


def test_marginales_predichas():
    """INDEPENDIENTE (chequeo): los tres std coinciden con lo predicho.

    Media = 1 por construcción (unfolding). std Δk = 1 (Poisson),
    std Δr = 0.7475 (Rayleigh + mínimo local), std Δθ = 1/sqrt(3)
    (uniforme por definición). Tolerancia 0.03: ~2-4 veces el SE del
    std muestral; estos valores confirman leyes ya conocidas, no
    descubren nada nuevo.
    """
    dk, dr, dt = _datos()
    for x in (dk, dr, dt):
        assert abs(x.mean() - 1.0) < 1e-9, x.mean()
    assert abs(dk.std() - 1.0) < 0.03, dk.std()
    assert abs(dr.std() - 0.7475) < 0.03, dr.std()
    assert abs(dt.std() - 1.0 / np.sqrt(3)) < 0.03, dt.std()


def test_d3_es_resumen_derivado():
    """DERIVADO: D3 y su CV no aportan información independiente.

    D3 = sqrt(Δk² + Δr² + Δθ²) es función determinista de los catetos;
    su CV queda fijado por las marginales bajo independencia. Este
    test solo comprueba que el resumen derivado es coherente con el
    control remezclado (misma hipótesis nula que las correlaciones),
    no es evidencia adicional.
    """
    dk, dr, dt = _datos()
    res = analizar_3d(dk, dr, dt)
    d = res["derivado"]
    assert res["veredicto"] is True
    assert abs(d["d3_cv"] - d["cv_shuf_media"]) < 0.05 * d["cv_shuf_media"], (
        d["d3_cv"], d["cv_shuf_media"])
    assert abs(d["sigma_diff"]) < 1.5, d["sigma_diff"]


def test_medias_condicionales_derivado():
    """DERIVADO: las medias condicionales son la segunda vista de las
    mismas correlaciones (E[Δr|Δk] plano <=> corr(Δk,Δr) = 0). No
    añaden evidencia independiente; se comprueba solo que son planas.
    """
    dk, dr, dt = _datos()
    for lo, hi in [(0, 0.3), (0.6, 1.0), (1.5, 10.0)]:
        m = (dk >= lo) & (dk < hi)
        assert 0.9 < dr[m].mean() < 1.1, (lo, hi, dr[m].mean())
        assert 0.9 < dt[m].mean() < 1.1, (lo, hi, dt[m].mean())


if __name__ == "__main__":
    test_correlaciones_por_pares()
    test_marginales_predichas()
    test_d3_es_resumen_derivado()
    test_medias_condicionales_derivado()
    print("4/4 pruebas de Pitágoras 3D pasaron")
