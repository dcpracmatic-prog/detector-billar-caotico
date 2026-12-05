"""Pruebas de Nicómaco aplicado a la suma de fases.

Medido 2026-12-05 (ver README, sección Nicómaco):
- Los pesos suman n^3 exacto.
- En caos |Z_Nic| final ~0.003-0.007 con ~11,000 emisiones,
  del orden de 1/sqrt(n) = 0.0095, mientras |S_0.5| se queda en 3-6.
- Z_Nic es casi el promedio simple: |Z_Nic - Z_simple| < 1e-3.
- S_Nic,0.5 coincide con Z_Nic en <1e-3, en caos y en controles:
  en caos colapsa como 1/sqrt(n), no se queda en O(1).
- Control fase constante: |Z_Nic| = 1 exacto. Sesgado: 0.9848.
- La órbita regular pi/4 da |Z_Nic| = sqrt(2)/n^2 exacto por choque
  (3.5e-9 a n=20,000, pendiente -2): sus 4 fases suman 0 en cada
  ciclo y solo queda el residuo del gradiente de pesos. Z_Nic mide
  la media del fasor, no el caos.
"""
import math
import sys

sys.path.insert(0, "../src")
sys.path.insert(0, "src")

import numpy as np

from nicomaco import (pesos_nicomaco, z_nic, s_nic_sigma, s_sigma,
                      correr_nicomaco, correr_nicomaco_colisiones,
                      control_fases)


def test_pesos_suman_n_cubo_exacto():
    for n in [1, 2, 5, 100, 1000]:
        assert pesos_nicomaco(n).sum() == n ** 3


def test_z_nic_dentro_del_circulo_unidad():
    rng = np.random.default_rng(0)
    fases = rng.uniform(0, 2 * math.pi, size=5000)
    z, _ = z_nic(fases)
    assert abs(z) <= 1.0 + 1e-12


def test_fase_constante_z_nic_es_uno():
    z, _ = z_nic(np.full(1000, 0.7))
    assert abs(abs(z) - 1.0) < 1e-12
    # S_Nic,0.5 es 1 solo a O(1/n): los pesos w^-0.5 varían entre
    # 1/999.5 y 1/1000.5, así que la suma difiere de 1 en ~5e-4.
    assert abs(abs(s_nic_sigma(np.full(1000, 0.7), 0.5)) - 1.0) < 1e-3


def test_fase_sesgada_z_nic_es_la_media_del_fasor():
    f = control_fases("sesgado", 11070)
    z, _ = z_nic(f)
    # sin(0.3)/0.3 = 0.98507, la media del fasor de U[-0.3, 0.3]
    assert abs(abs(z) - 0.98507) < 0.005


def test_z_nic_casi_el_promedio_simple():
    rng = np.random.default_rng(1)
    fases = rng.uniform(0, 2 * math.pi, size=10000)
    z, zs = z_nic(fases)
    assert abs(abs(z) - abs(zs)) < 1e-3


def test_s_nic_sigma_coincide_con_z_nic():
    rng = np.random.default_rng(2)
    fases = rng.uniform(0, 2 * math.pi, size=5000)
    z, _ = z_nic(fases)
    assert abs(abs(s_nic_sigma(fases, 0.5)) - abs(z)) < 1e-3


def test_caos_z_nic_colapsa_y_s_sigma_no():
    r = correr_nicomaco(n=20000, base=0.4321, m=8, delta=1e-8, r_disp=0.35)
    fin = r["medidas"][-1]
    assert fin["z_nic"] < 0.02  # medido 0.0028
    assert fin["z_nic"] > 0.0005  # no es exactamente cero
    assert fin["s_sigma"] > 3.0  # medido 4.81, la espiral no colapsa
    assert fin["s_nic_sigma"] < 0.02  # colapsa igual que Z_Nic


def test_pi_cuarto_por_choque_z_nic_es_raiz2_sobre_n2():
    # Las 4 fases suman 0 en cada ciclo; solo queda el residuo del
    # gradiente de pesos: |Z_Nic| = sqrt(2)/n^2 exacto, pendiente -2.
    r = correr_nicomaco_colisiones(n=20000, base=math.pi / 4, r_disp=0.35)
    assert abs(r["z_nic_final"] - math.sqrt(2) / 20000 ** 2) < 1e-15
    assert abs(r["pendiente"] - (-2.0)) < 1e-9


if __name__ == "__main__":
    test_pesos_suman_n_cubo_exacto()
    test_z_nic_dentro_del_circulo_unidad()
    test_fase_constante_z_nic_es_uno()
    test_fase_sesgada_z_nic_es_la_media_del_fasor()
    test_z_nic_casi_el_promedio_simple()
    test_s_nic_sigma_coincide_con_z_nic()
    test_caos_z_nic_colapsa_y_s_sigma_no()
    test_pi_cuarto_por_choque_z_nic_es_raiz2_sobre_n2()
    print("8/8 pruebas de Nicómaco pasaron")
