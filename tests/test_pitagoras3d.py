"""Pruebas de Pitágoras 3D (tiempo, radio, fase).

Medido 2026-12-05 (ver README, sección Pitágoras 3D):
- n=20,000, 16 ángulos, 5,906 pares: D3 media 2.0071, CV 0.4621,
  remezclado 0.4615±0.0022 (+0.24 sigmas). Correlaciones ~0.01.
- Δθ std 0.5785, igual que uniforme en [0,pi] (1/sqrt(3) = 0.5774):
  el ángulo entre dos fasores casi cero es ruido uniforme.
- n=15,000: 4,437 pares, CV 0.4575, remezclado 0.4581±0.0024
  (-0.25 sigmas). El veredicto es el mismo en ambas n.

Ojo de diseño: con solo 4 ángulos a n=10,000 (~180 pares por
ángulo) las correlaciones por ángulo fluctúan hasta ±0.17, porque
el error estándar de una correlación es ~1/sqrt(N). Por eso el
test usa los 16 ángulos (unos 2,900 pares, error ~0.019) y el
umbral 0.06, que es 6 veces el valor medido en el ensamble
completo y 3 sigmas del ruido del subconjunto.
"""
import sys

sys.path.insert(0, "../src")
sys.path.insert(0, "src")

import numpy as np

from espiral import correr_espiral
from gue import ANGULOS
from pitagoras3d import pares_3d, correlacion

_DATOS = None


def _datos():
    global _DATOS
    if _DATOS is None:
        DK, DR, DT = [], [], []
        for ang in ANGULOS:
            r = correr_espiral(n=10000, base=ang, m=8, delta=1e-8,
                               r_disp=0.35, sigma=0.5)
            dk, dr, dtheta = pares_3d(r)
            DK.append(dk / dk.mean())
            DR.append(dr / dr.mean())
            DT.append(dtheta / dtheta.mean())
        _DATOS = (np.concatenate(DK), np.concatenate(DR),
                  np.concatenate(DT))
    return _DATOS


def test_pitagoras3d_independencia():
    dk, dr, dt = _datos()
    d3 = np.sqrt(dk ** 2 + dr ** 2 + dt ** 2)
    assert abs(correlacion(dk, dr)) < 0.06
    assert abs(correlacion(dk, dt)) < 0.06
    assert abs(correlacion(dr, dt)) < 0.06
    rng = np.random.default_rng(42)
    cvs = []
    for _ in range(20):
        ds = np.sqrt(rng.permutation(dk) ** 2 + rng.permutation(dr) ** 2
                     + rng.permutation(dt) ** 2)
        cvs.append(ds.std() / ds.mean())
    cvs = np.array(cvs)
    cv = d3.std() / d3.mean()
    assert abs(cv - cvs.mean()) < 0.05 * cvs.mean(), (cv, cvs.mean())


def test_dtheta_es_ruido_uniforme():
    dk, dr, dt = _datos()
    # Ángulo entre dos fasores casi cero: uniforme en [0, pi],
    # std normalizada 1/sqrt(3) = 0.5774.
    assert abs(dt.std() - 1 / np.sqrt(3)) < 0.03, dt.std()


def test_medias_condicionales_planas():
    dk, dr, dt = _datos()
    for lo, hi in [(0, 0.3), (0.6, 1.0), (1.5, 10.0)]:
        m = (dk >= lo) & (dk < hi)
        assert 0.9 < dr[m].mean() < 1.1, (lo, hi, dr[m].mean())
        assert 0.9 < dt[m].mean() < 1.1, (lo, hi, dt[m].mean())


if __name__ == "__main__":
    test_pitagoras3d_independencia()
    test_dtheta_es_ruido_uniforme()
    test_medias_condicionales_planas()
    print("3/3 pruebas de Pitágoras 3D pasaron")
