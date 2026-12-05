"""Pruebas de la espiral zeta. Correr con: python3 -m pytest tests/ -q
o con: python3 tests/test_espiral.py
"""
import sys

sys.path.insert(0, "src")
from espiral import correr_espiral, correr_nulo_sesgado, veredicto_espiral


def test_ceros_de_la_fase_existen_y_son_los_medidos():
    r = correr_espiral(n=20000, base=0.4321, m=8, delta=1e-8, sigma=0.5)
    assert r["n_ceros"] == 375, r["n_ceros"]
    assert r["ceros"][0][0] == 112 and abs(r["ceros"][0][1] - 0.030) < 0.005
    assert r["ceros"][1][0] == 123 and abs(r["ceros"][1][1] - 0.0078) < 0.005
    assert r["z_min"] < 0.01
    assert "EN LA LÍNEA" in veredicto_espiral(r)


def test_sigma_05_ata_la_espiral_sigma_0_la_deja_caminar():
    r05 = correr_espiral(n=20000, base=0.4321, m=8, delta=1e-8, sigma=0.5)
    r0 = correr_espiral(n=20000, base=0.4321, m=8, delta=1e-8, sigma=0.0)
    assert r05["s_mod_max"] < 10.0, r05["s_mod_max"]
    assert r0["s_mod_max"] > 50.0, r0["s_mod_max"]
    # sigma no toca el mecanismo: R es el mismo en los dos
    assert abs(r05["R"] - r0["R"]) < 1e-12


def test_pool_vacio_es_el_cero_exacto_del_canal():
    r = correr_espiral(n=20000, base=0.4321, m=8, delta=1e-8, sigma=0.5)
    assert r["pool_vacio"] == 3079, r["pool_vacio"]
    assert abs(r["pool_media"] - 1.96) < 0.1


def test_control_sesgado_fuera_de_la_linea():
    nulo = correr_nulo_sesgado(11070, sigma=0.0)
    assert nulo["s_mod_sobre_emit"] > 0.5, nulo
    r = correr_espiral(n=20000, base=0.4321, m=8, delta=1e-8, sigma=0.5)
    assert r["s_mod_final"] / r["emitidos"] < 0.01


def test_pi_cuarto_sin_espiral():
    r = correr_espiral(n=20000, base=0.7853981633974483, m=1, delta=0.0)
    assert r["emitidos"] == 0
    assert r["n_ceros"] == 0
    assert r["s_mod_max"] == 0.0
    assert "SIN ESPIRAL" in veredicto_espiral(r)


def test_barrido_pequeno_robusto():
    """Mini-barrido: en todas las combinaciones caóticas R se queda
    en 0.5 y hay ceros; pi/4 sigue regular."""
    from espiral import correr_espiral as ce
    for ang in [0.4321, 1.559773826730817, 4.249033411174092, 2.091131581594794]:
        for r in [0.20, 0.45]:
            s = ce(n=5000, base=ang, m=8, delta=1e-8, r_disp=r, sigma=0.5)
            assert abs(s["R"] - 0.5) <= 0.005, (ang, r, s["R"])
            assert s["n_ceros"] > 0, (ang, r)
    s = ce(n=5000, base=0.7853981633974483, m=8, delta=1e-8, r_disp=0.35)
    assert s["emitidos"] == 0


def test_centro_lejos_es_efecto_rafaga_no_del_angulo():
    """La espiral más lejos del origen (2.0911, r=0.45, |S|max=10.15)
    es efecto de las ráfagas de la superposición: con M=1 el mismo
    ángulo da |S|max=3.59. Monte Carlo con bloques de 8 ángulos
    iguales da |S|max media 9.29, con bloques de 1 da 3.34."""
    r8 = correr_espiral(n=10000, base=2.091131581594794, m=8, delta=1e-8,
                        r_disp=0.45, sigma=0.5)
    r1 = correr_espiral(n=10000, base=2.091131581594794, m=1, delta=0.0,
                        r_disp=0.45, sigma=0.5)
    assert r8["s_mod_max"] > 9.0, r8["s_mod_max"]
    assert r1["s_mod_max"] < 5.0, r1["s_mod_max"]


def test_domesticada_por_bloques():
    """Domesticar la ráfaga: promedio por bloque de M emisiones.
    2.0911, r=0.45, M=8: |S|max=10.49 -> |S_dom|max=3.09.
    Con M=1 la domesticada es idéntica a la cruda."""
    r8 = correr_espiral(n=20000, base=2.091131581594794, m=8, delta=1e-8,
                        r_disp=0.45, sigma=0.5)
    r1 = correr_espiral(n=20000, base=2.091131581594794, m=1, delta=0.0,
                        r_disp=0.45, sigma=0.5)
    assert r8["s_mod_max"] > 9.0, r8["s_mod_max"]
    assert r8["s_dom_mod_max"] < 4.0, r8["s_dom_mod_max"]
    assert abs(r1["s_dom_mod_max"] - r1["s_mod_max"]) < 1e-12
    assert abs(r1["s_dom_final"] - r1["s_mod_final"]) < 1e-12


def test_escala_sqrt_m_y_domesticada_plana():
    """|S|max crece ~sqrt(M): 1.49, 6.01, 10.38 en M=1, 8, 32.
    |S_dom|max no crece: 1.49, 1.60, 1.07. El detector corregido
    no depende de M."""
    vals = {}
    for m in [1, 8, 32]:
        s = correr_espiral(n=10000, base=0.4321, m=m,
                           delta=1e-8 if m > 1 else 0.0,
                           r_disp=0.35, sigma=0.5)
        vals[m] = s
    assert vals[1]["s_mod_max"] < vals[8]["s_mod_max"] < vals[32]["s_mod_max"]
    ratio = vals[32]["s_mod_max"] / vals[8]["s_mod_max"]
    assert 1.2 < ratio < 2.5, ratio
    for m in [1, 8, 32]:
        assert vals[m]["s_dom_mod_max"] < 3.0, (m, vals[m]["s_dom_mod_max"])


def test_gue_es_poisson_no_gue():
    """La prueba de fuego: los espacios entre ceros son Poisson,
    no GUE. Varianza ~1.0 (GUE 0.178) y fracción s<0.2 ~0.17
    (GUE 0.009). Medido en 16 ángulos: varianza 0.9957."""
    from gue import ANGULOS, espacios_normalizados
    import numpy as np
    todos = []
    for ang in ANGULOS[:4]:
        r = correr_espiral(n=20000, base=ang, m=8, delta=1e-8,
                           r_disp=0.35, sigma=0.5)
        todos.append(espacios_normalizados(r["ceros"]))
    s = np.concatenate(todos)
    assert len(s) > 1000
    assert s.var() > 0.7, s.var()
    assert (s < 0.2).mean() > 0.10, (s < 0.2).mean()


def test_pitagoras_hipotenusa_igual_que_mezcla():
    """Pitágoras: D medida igual que D remezclada (sin memoria).
    Correlación ~0 y medias condicionales ~1 en todos los bines."""
    from pitagoras import pares_cero, correlacion
    from gue import ANGULOS
    import numpy as np
    DK, DZ = [], []
    for ang in ANGULOS[:4]:
        r = correr_espiral(n=20000, base=ang, m=8, delta=1e-8,
                           r_disp=0.35, sigma=0.5)
        dk, dz, _ = pares_cero(r)
        DK.append(dk / dk.mean())
        DZ.append(dz / dz.mean())
    dk = np.concatenate(DK)
    dz = np.concatenate(DZ)
    d = np.sqrt(dk ** 2 + dz ** 2)
    r_pearson, _ = correlacion(dk, dz)
    assert abs(r_pearson) < 0.05, r_pearson
    rng = np.random.default_rng(5)
    stds = []
    for _ in range(20):
        stds.append(np.sqrt(dk ** 2 + rng.permutation(dz) ** 2).std())
    stds = np.array(stds)
    assert abs(d.std() - stds.mean()) < 0.05 * stds.mean(), (d.std(), stds.mean())
    for lo, hi in [(0, 0.2), (0.5, 1.0), (2.0, 10.0)]:
        m = (dk >= lo) & (dk < hi)
        assert 0.9 < dz[m].mean() < 1.1, (lo, hi, dz[m].mean())


if __name__ == "__main__":
    test_ceros_de_la_fase_existen_y_son_los_medidos()
    test_sigma_05_ata_la_espiral_sigma_0_la_deja_caminar()
    test_pool_vacio_es_el_cero_exacto_del_canal()
    test_control_sesgado_fuera_de_la_linea()
    test_pi_cuarto_sin_espiral()
    test_barrido_pequeno_robusto()
    test_centro_lejos_es_efecto_rafaga_no_del_angulo()
    test_domesticada_por_bloques()
    test_escala_sqrt_m_y_domesticada_plana()
    test_gue_es_poisson_no_gue()
    test_pitagoras_hipotenusa_igual_que_mezcla()
    print("11/11 pruebas de la espiral pasaron")
