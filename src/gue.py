"""La prueba de fuego (GUE): espacios entre los ceros.

En la zeta de Riemann, los espacios entre ceros consecutivos,
una vez normalizados por su media (unfolding), siguen la
estadística del Gaussian Unitary Ensemble (GUE): la curva de
Wigner p(s) = (32/pi^2) s^2 exp(-4 s^2 / pi), con repulsión de
nivel ~s^2 en s -> 0. Los controles son Poisson p(s) = exp(-s)
(puntos sin correlación, varianza 1) y GOE p(s) = (pi/2) s
exp(-pi s^2 / 4) (repulsión ~s, varianza ~0.286).

Aquí los "ceros" son los mínimos locales de |z(k)| < 0.05.
Se juntan los ceros de los 16 ángulos del ensamble (cada ángulo
se normaliza por su propio espaciamiento medio: unfolding) y se
compara el histograma con las tres curvas.

Uso:
    python3 src/gue.py              # 16 ángulos, n=20000, ~1 min
    python3 src/gue.py --n 50000   # más ceros, más lento

Salida: gue.png (histograma + curvas) y la tabla en pantalla.
"""
import argparse
import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from espiral import correr_espiral

ANGULOS = [
    0.432100000000000, 1.428394356158369, 1.990251345990919,
    5.009994925965566, 4.249033411174092, 2.457413781839525,
    2.091131581594794, 3.759284769695963, 1.173285491333398,
    4.227050891068932, 5.917521925323705, 1.559773826730817,
    5.961996111458747, 4.192376561720188, 0.602544499913779,
    2.776160498594735,
]


def p_gue(s):
    return (32.0 / math.pi ** 2) * s ** 2 * np.exp(-4 * s ** 2 / math.pi)


def p_goe(s):
    return (math.pi / 2.0) * s * np.exp(-math.pi * s ** 2 / 4.0)


def p_poisson(s):
    return np.exp(-s)


def espacios_normalizados(ceros):
    """ceros: lista de k. Devuelve los espacios / media."""
    ks = np.array([c[0] for c in ceros], dtype=float)
    if len(ks) < 3:
        return np.zeros(0)
    d = np.diff(ks)
    return d / d.mean()


# -------------------------------------------------------------------
# Refuerzo GUE vs Poisson (2026-12-05): KS reproducible, bootstrap
# por bloques, intervalos de confianza y sensibilidad al umbral.
#
# Las funciones nuevas no tocan las existentes. La idea central:
# los ceros se definen sobre |z(k)|, así que una vez guardada z
# se pueden redefinir los ceros con otro umbral SIN volver a correr
# el billar: mismo experimento, misma semilla, solo cambia la
# definición del cero. Eso es lo que hace honesta la tabla de
# sensibilidad al umbral.
# -------------------------------------------------------------------
from scipy import stats as _stats
from scipy.special import erf as _erf


def F_poisson(s):
    """CDF de Poisson (exponencial de media 1): 1 - exp(-s)."""
    s = np.asarray(s, dtype=float)
    return 1.0 - np.exp(-s)


def F_gue(s):
    """CDF de Wigner (GUE): p(s) = (32/pi^2) s^2 exp(-4 s^2 / pi).

    Integral cerrada: F(s) = erf(2s/sqrt(pi)) - (4s/pi) exp(-4 s^2/pi).
    Verificada contra integración numérica: diferencia < 1e-16 en
    s = 0.1, 0.5, 1, 2, 3.
    """
    s = np.asarray(s, dtype=float)
    x = 2.0 * s / math.sqrt(math.pi)
    return _erf(x) - (4.0 * s / math.pi) * np.exp(-4.0 * s ** 2 / math.pi)


def ks_espaciamientos(s):
    """KS de los espaciados normalizados contra Poisson y contra GUE.

    Determinista: la misma entrada da siempre la misma salida
    (scipy.stats.kstest con las CDF teóricas, sin parámetros
    estimados: la media es 1 por construcción del unfolding).
    Sobre los 5,906 espaciados del ensamble reproduce
    D = 0.0344 (Poisson) y D = 0.2701 (GUE).
    """
    s = np.asarray(s, dtype=float)
    s = s[np.isfinite(s)]
    r_pois = _stats.kstest(s, F_poisson)
    r_gue = _stats.kstest(s, F_gue)
    return dict(n=len(s),
                D_pois=float(r_pois.statistic),
                p_pois=float(r_pois.pvalue),
                D_gue=float(r_gue.statistic),
                p_gue=float(r_gue.pvalue))


def _ks_d(s, cdf):
    """Estadístico D de Kolmogorov-Smirnov (sin p-valor).

    Misma definición que scipy.stats.kstest: máx sobre los puntos
    ordenados de |F_emp - F_teor| en ambos lados del salto.
    Se usa dentro del bootstrap, donde el p-valor no hace falta.
    """
    s = np.sort(np.asarray(s, dtype=float))
    n = len(s)
    f = cdf(s)
    d_mas = np.max(np.arange(1, n + 1) / n - f)
    d_menos = np.max(f - np.arange(0, n) / n)
    return float(max(d_mas, d_menos))


def ceros_desde_z(z, umbral=0.05):
    """Ceros (mínimos locales de |z| < umbral) a partir de z guardada.

    Regla idéntica a la de correr_espiral: mínimo local estricto
    por la izquierda, no estricto por la derecha, por debajo del
    umbral. Devuelve el array de k (1-indexado, como en espiral).
    """
    mod = np.abs(np.asarray(z, dtype=complex))
    es_min = ((mod[1:-1] < mod[:-2]) & (mod[1:-1] <= mod[2:])
              & (mod[1:-1] < umbral))
    return np.nonzero(es_min)[0] + 2


def ensamble_z(n=20000, m=8, delta=1e-8, r_disp=0.35, sigma=0.5,
               angulos=ANGULOS):
    """Corre el ensamble una vez y devuelve la lista de z por ángulo.

    Se guarda z (no solo los ceros) para poder redefinir los ceros
    con otro umbral sobre los MISMOS datos.
    """
    return [correr_espiral(n=n, base=ang, m=m, delta=delta,
                           r_disp=r_disp, sigma=sigma)["z"]
            for ang in angulos]


def espaciamientos_desde_zs(zs, umbral=0.05):
    """Espaciados normalizados por ángulo a partir de las z guardadas.

    Cada ángulo se normaliza por su propio espaciamiento medio
    (unfolding). Devuelve (por_angulo, concatenados, n_ceros_total).
    """
    por_angulo = []
    n_ceros = 0
    for z in zs:
        ks = ceros_desde_z(z, umbral)
        n_ceros += len(ks)
        if len(ks) >= 3:
            d = np.diff(ks).astype(float)
            por_angulo.append(d / d.mean())
        else:
            por_angulo.append(np.zeros(0))
    concat = np.concatenate([a for a in por_angulo if len(a)]) \
        if any(len(a) for a in por_angulo) else np.zeros(0)
    return por_angulo, concat, n_ceros


def espaciamientos_crudos_desde_zs(zs, umbral=0.05):
    """Espaciados SIN normalizar (en choques), concatenados."""
    crudos = []
    for z in zs:
        ks = ceros_desde_z(z, umbral)
        if len(ks) >= 2:
            crudos.append(np.diff(ks).astype(float))
    return np.concatenate(crudos) if crudos else np.zeros(0)


def tasa_teorica_iid(umbral, m=8):
    """Tasa iid de Rayleigh por 1000 choques.

    P(cero por choque) = (1/3)(1 - exp(-3 M a^2)): la integral de
    mínimos locales de muestras Rayleigh independientes (ver el
    notebook GPU, Derivación A). Con M=8, a=0.05 da 19.41.
    """
    return (1000.0 / 3.0) * (1.0 - math.exp(-3.0 * m * umbral ** 2))


def ic_tasa(n_ceros, n_choques):
    """Tasa de ceros por 1000 choques con IC 95% (aprox. Poisson).

    El conteo de ceros es casi Poisson: error estándar sqrt(N)/T.
    """
    tasa = 1000.0 * n_ceros / n_choques
    se = 1000.0 * math.sqrt(n_ceros) / n_choques
    return dict(tasa=tasa, se=se,
                ic95=(tasa - 1.96 * se, tasa + 1.96 * se))


def ic_media_espaciado(crudos):
    """Espaciado medio (choques) con IC 95% (aprox. normal, N grande)."""
    c = np.asarray(crudos, dtype=float)
    media = float(c.mean())
    se = float(c.std(ddof=1) / math.sqrt(len(c)))
    return dict(media=media, se=se, n=len(c),
                ic95=(media - 1.96 * se, media + 1.96 * se))


def bootstrap_bloques(por_angulo, long_bloque=64, n_boot=1000,
                      semilla=12345):
    """Bootstrap por bloques circulares sobre los espaciados.

    Cada ángulo se remuestrea por separado (los bloques no cruzan
    de un ángulo a otro) y luego se concatenan. En cada réplica se
    recalculan D vs Poisson, la fracción s<0.2 y la varianza.
    Devuelve, para cada estadístico, la distribución bootstrap y
    el IC 95% por percentiles.

    Por qué bloques de ~50-100 espaciados: el tiempo de
    correlación del fasor es ~1.5 choques y el espaciamiento medio
    ~53 choques, así que dos espaciados consecutivos están ~53
    choques aparte, miles de veces el tiempo de correlación: son
    casi independientes y el bloque es conservador. Un bloque de
    64 espaciados abarca ~64 x 53 = 3,400 choques; la única
    correlación medida, C_|z|(1) = +0.11, muere en 1-2 choques.
    El análisis verifica que L=32 y L=128 dan los mismos IC.

    Ojo con D_pois: el bootstrap remuestrea DE los datos, así que
    la CDF remuestreada se queda pegada a la empírica y D se queda
    pegado al observado (IC casi degenerado). Eso NO calibra la
    hipótesis nula; solo dice que la desviación no la mueven unos
    pocos puntos. La calibración de D es calibracion_poisson y el
    p-valor de ks_espaciamientos. Para D el bootstrap sí da algo
    útil: D_vs_emp, la distancia KS entre cada réplica y los datos
    originales, que mide el ruido de remuestreo de la CDF (~0.018
    al percentil 95): D=0.0344 es ~2 veces ese ruido.
    """
    rng = np.random.default_rng(semilla)
    s_orig = np.concatenate([s for s in por_angulo if len(s)])
    dist = {"D_pois": [], "frac_s02": [], "var": [], "D_vs_emp": []}
    for _ in range(n_boot):
        remuestreados = []
        for s in por_angulo:
            n = len(s)
            if n == 0:
                continue
            n_bloques = int(math.ceil(n / long_bloque))
            inicios = rng.integers(0, n, size=n_bloques)
            serie = np.concatenate(
                [s[(np.arange(ini, ini + long_bloque) % n)]
                 for ini in inicios])[:n]
            remuestreados.append(serie)
        s_boot = np.concatenate(remuestreados)
        dist["D_pois"].append(_ks_d(s_boot, F_poisson))
        dist["frac_s02"].append(float((s_boot < 0.2).mean()))
        dist["var"].append(float(s_boot.var()))
        # D entre la réplica y los datos originales: el ruido de
        # remuestreo de la CDF empírica (KS de dos muestras).
        dist["D_vs_emp"].append(
            float(_stats.ks_2samp(s_boot, s_orig).statistic))
    out = {}
    for k, v in dist.items():
        v = np.array(v)
        out[k] = dict(media=float(v.mean()), std=float(v.std(ddof=1)),
                      ic95=(float(np.percentile(v, 2.5)),
                            float(np.percentile(v, 97.5))))
    return out


def calibracion_poisson(n, d_obs, n_boot=2000, semilla=777):
    """Calibración paramétrica de D bajo la hipótesis nula Poisson.

    Simula muestras exponenciales(1) de tamaño n, calcula D contra
    Poisson en cada una y devuelve la distribución nula: sus
    percentiles y el p-valor empírico (fracción con D >= d_obs).
    Es la calibración correcta de D: el bootstrap por bloques
    remuestrea DE los datos, así que su D se queda pegado al
    observado (ver docs/gue-reinforcement.md, §3) y no calibra la hipótesis nula.
    Con n=5906 el percentil 95 nulo es ~0.0177 (el valor crítico
    clásico 1.36/sqrt(n)); D=0.0344 es ~2 veces ese valor.
    """
    rng = np.random.default_rng(semilla)
    ds = np.array([_ks_d(rng.exponential(1.0, size=n), F_poisson)
                   for _ in range(n_boot)])
    return dict(n=n, d_obs=float(d_obs), media=float(ds.mean()),
                p95=float(np.percentile(ds, 95)),
                p99=float(np.percentile(ds, 99)),
                p_emp=float((ds >= d_obs).mean()),
                n_boot=n_boot)


def sensibilidad_umbral(zs, umbrales=(0.02, 0.03, 0.05, 0.08, 0.10)):
    """Repite el análisis GUE/Poisson para varios umbrales, mismos datos.

    Los ceros se redefinen por umbral a partir de las z guardadas;
    los espaciados se renormalizan por su media en cada umbral.
    Devuelve una fila por umbral con tasa, espaciado medio, KS
    contra Poisson y contra GUE, fracción s<0.2, varianza y la
    tasa teórica iid de Rayleigh.
    """
    n_choques = sum(len(z) for z in zs)
    filas = []
    for a in umbrales:
        por_ang, s, n_ceros = espaciamientos_desde_zs(zs, umbral=a)
        crudos = espaciamientos_crudos_desde_zs(zs, umbral=a)
        ks = ks_espaciamientos(s)
        filas.append(dict(
            umbral=a, n_ceros=n_ceros, n_espaciados=len(s),
            tasa=1000.0 * n_ceros / n_choques,
            espaciado_medio=float(crudos.mean()),
            D_pois=ks["D_pois"], p_pois=ks["p_pois"],
            D_gue=ks["D_gue"], p_gue=ks["p_gue"],
            frac_s02=float((s < 0.2).mean()),
            var=float(s.var()),
            tasa_teorica=tasa_teorica_iid(a)))
    return filas


def main():
    p = argparse.ArgumentParser(description="Prueba de fuego GUE")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--m", type=int, default=8)
    a = p.parse_args()
    todos = []
    total_ceros = 0
    for ang in ANGULOS:
        r = correr_espiral(n=a.n, base=ang, m=a.m, delta=1e-8,
                           r_disp=0.35, sigma=0.5)
        total_ceros += r["n_ceros"]
        todos.append(espacios_normalizados(r["ceros"]))
        print(f"ángulo {ang:.4f}: {r['n_ceros']} ceros, "
              f"espacio medio {a.n / max(r['n_ceros'], 1):.1f}",
              flush=True)
    s = np.concatenate(todos)
    print(f"\nCeros totales: {total_ceros}, espacios: {len(s)}")
    print(f"Media: {s.mean():.4f} (debe ser 1 por construcción)")
    print(f"Varianza: {s.var():.4f}  (GUE 0.178, GOE 0.286, Poisson 1.000)")
    print(f"Fracción con s < 0.2: {(s < 0.2).mean():.4f}  "
          f"(GUE 0.009, GOE 0.031, Poisson 0.181)")
    print(f"Fracción con s < 0.5: {(s < 0.5).mean():.4f}  "
          f"(GUE 0.118, GOE 0.185, Poisson 0.393)")
    print(f"Fracción con s > 2: {(s > 2).mean():.4f}  "
          f"(GUE 0.026, GOE 0.053, Poisson 0.135)")
    # Histograma vs curvas
    bordes = np.linspace(0, 3.0, 13)
    hist, _ = np.histogram(s, bins=bordes, density=True)
    centros = 0.5 * (bordes[:-1] + bordes[1:])
    print("\n s_centro  medido   GUE    GOE    Poisson")
    for c, h in zip(centros, hist):
        print(f"  {c:.2f}     {h:.3f}   {p_gue(c):.3f}  {p_goe(c):.3f}  "
              f"{p_poisson(c):.3f}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = np.linspace(0, 3, 300)
        plt.figure(figsize=(9, 5))
        plt.hist(s, bins=bordes, density=True, alpha=0.6,
                 label=f"billiard zeros (n={len(s)})")
        plt.plot(x, p_gue(x), label="GUE (Wigner)")
        plt.plot(x, p_goe(x), label="GOE")
        plt.plot(x, p_poisson(x), label="Poisson")
        plt.xlabel("normalized spacing s")
        plt.ylabel("density")
        plt.title("Spacings between zeros: billiard vs GUE / GOE / Poisson")
        plt.legend()
        plt.tight_layout()
        plt.savefig("gue.png", dpi=110)
        print("\ngue.png guardada")
    except Exception as e:  # noqa: BLE001
        print(f"\nNo se pudo dibujar gue.png: {e}")


if __name__ == "__main__":
    main()
