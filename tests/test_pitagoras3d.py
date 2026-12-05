"""Pruebas de Pitágoras 3D (tiempo, radio, fase).

Medido 2026-12-05 (ver README, sección Pitágoras 3D):
- n=20,000, 16 ángulos, 5,906 pares: D3 media 2.0071, CV 0.4621,
  remezclado 0.4615±0.0022 (+0.24 sigmas). Correlaciones ~0.01.
- Δθ std 0.5785, igual que uniforme en [0,pi] (1/sqrt(3) = 0.5774):
  el ángulo entre dos fasores casi cero es ruido uniforme.
- n=15,000: 4,437 pares, CV 0.4575, remezclado 0.4581±0.0024
  (-0.25 sigmas). El veredicto es el mismo en ambas n.
"""
import sys

sys.path.insert(0, "../src")
sys.path.insert(0, "src")

import numpy as np

from espiral import correr_espiral
from gue import ANGULOS
from pitagoras3d import pares_3d, correlacion


def _colectar(n, angulos):
    DK, DR, DT = [], [], []
    for ang in angulos:
        r = correr_espiral(n=n, base=ang, m=8, delta=1e-8,
                           r_disp=0.35, sigma=0.5)
        dk, dr, dtheta = pares_3d(r)
        DK.append(dk / dk.mean())
        DR.append(dr / dr.mean())
        DT.append(dtheta / dtheta.mean())
    return (np.concatenate(DK), np.concatenate(DR), np.concatenate(DT))


def test_pitagoras3d_independencia():
    dk, dr, dt = _colectar(10000, ANGULOS[:4])
    d3 = np.sqrt(dk ** 2 + dr ** 2 + dt ** 2)
    assert abs(correlacion(dk, dr)) < 0.05
    assert abs(correlacion(dk, dt)) < 0.05
    assert abs(correlacion(dr, dt)) < 0.05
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
    dk, dr, dt = _colectar(10000, ANGULOS[:4])
    # Ángulo entre dos fasores casi cero: uniforme en [0, pi],
    # std normalizada 1/sqrt(3) = 0.5774.
    assert abs(dt.std() - 1 / np.sqrt(3)) < 0.03, dt.std()


def test_medias_condicionales_planas():
    dk, dr, dt = _colectar(10000, ANGULOS[:4])
    for lo, hi in [(0, 0.3), (0.6, 1.0), (1.5, 10.0)]:
        m = (dk >= lo) & (dk < hi)
        assert 0.9 < dr[m].mean() < 1.1, (lo, hi, dr[m].mean())
        assert 0.9 < dt[m].mean() < 1.1, (lo, hi, dt[m].mean())


if __name__ == "__main__":
    test_pitagoras3d_independencia()
    test_dtheta_es_ruido_uniforme()
    test_medias_condicionales_planas()
    print("3/3 pruebas de Pitágoras 3D pasaron")
