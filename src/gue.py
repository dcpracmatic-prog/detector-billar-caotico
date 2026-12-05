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
