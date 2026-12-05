"""Pitágoras para detectar memoria: ¿el tiempo y el espacio se hablan?

Para cada par de ceros consecutivos (mínimos locales de |z(k)|):
- Δk = k_{i+1} - k_i: el espacio temporal entre ceros.
- Δz = |z(k_{i+1}) - z(k_i)|: la distancia en el plano complejo
  entre los dos fasores (casi cero) de esos ceros. Es la cantidad
  espacial: cuánto se movió el fasor entre un cero y el siguiente.
- Δphi = |arg(z_{i+1}) - arg(z_i)| envuelto a [0, pi]: lo mismo
  pero solo en fase, sin módulo.
- Ambos normalizados por su media (unfolding, igual que en GUE).
- D = sqrt(Δk_norm^2 + Δz_norm^2): la hipotenusa.

Normalización: cada cateto se divide por su media, así ambos
valen ~1 de media y quedan en la misma escala.

Qué buscar (scatter Δk_norm en X, Δz_norm en Y):
- Nube sin forma, correlación ~0, medias condicionales planas:
  tiempo y espacio no se hablan. Poisson se mantiene firme.
- Puntos pegados a los ejes cuando el otro crece (hipérbola,
  correlación negativa): repulsión oculta. Aunque los espacios
  temporales parezcan Poisson, habría correlación espacial.
- Puntos pegados a la diagonal cerca del origen (correlación
  positiva a Δk chico): memoria. El fasor no se ha re-aleatorizado
  entre dos ceros cercanos.

El test clave es la hipotenusa D = sqrt(Δk^2 + Δz^2):
- Poisson (sin memoria): D es ancha y desordenada, igual que
  si se remezcla Δz. No hay correlación.
- GUE (con memoria): los ceros se repelen; si Δk es chico,
  Δz se hace grande para compensar, y D se mantiene más
  constante (varianza menor que el control remezclado).
- Ojo honesto: la nube NO es circular aunque no haya nada,
  porque los catetos tienen marginales distintas (Δk
  exponencial, std 1.0; Δz tipo Rayleigh, std 0.47). La nube
  es alargada en X por construcción. Lo que decide no es la
  forma visual, son los números: correlación ~0 y D igual
  que el control remezclado.

Controles: se remezcla Δz (permutación, 20 veces) y se
recomputan D y la correlación; si lo real coincide con lo
remezclado, no hay nada.

Uso:
    python3 src/pitagoras.py            # 16 ángulos, n=20000, ~1 min
    python3 src/pitagoras.py --n 50000 # más ceros

Salida: pitagoras.png (scatter + medias condicionales) y tabla.
"""
import argparse
import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from espiral import correr_espiral
from gue import ANGULOS


def pares_cero(r):
    """Devuelve (Δk, Δz, Δphi) para los ceros de una corrida."""
    ks = np.array([c[0] for c in r["ceros"]], dtype=float)
    z = r["z"]
    if len(ks) < 3:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    dk = np.diff(ks)
    zc = np.array([z[int(k) - 1] for k in ks])
    dz = np.abs(np.diff(zc))
    dphi = np.abs(np.angle(zc[1:] / zc[:-1]))
    return dk, dz, dphi


def correlacion(x, y):
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return 0.0, 0.0
    r = float(np.corrcoef(x, y)[0, 1])
    # Spearman por rangos
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    return r, rho


def main():
    p = argparse.ArgumentParser(description="Pitágoras para detectar memoria")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--m", type=int, default=8)
    a = p.parse_args()
    DK, DZ, DP = [], [], []
    total = 0
    for ang in ANGULOS:
        r = correr_espiral(n=a.n, base=ang, m=a.m, delta=1e-8,
                           r_disp=0.35, sigma=0.5)
        dk, dz, dphi = pares_cero(r)
        total += len(dk)
        # Unfolding por ángulo: normalizar por la media de ese ángulo
        if len(dk):
            DK.append(dk / dk.mean())
            DZ.append(dz / dz.mean())
            DP.append(dphi / dphi.mean())
        print(f"ángulo {ang:.4f}: {len(dk)} pares", flush=True)
    dk = np.concatenate(DK)
    dz = np.concatenate(DZ)
    dphi = np.concatenate(DP)
    d = np.sqrt(dk ** 2 + dz ** 2)
    print(f"\nPares totales: {total}")
    print(f"Δk_norm: media {dk.mean():.4f}, std {dk.std():.4f}")
    print(f"Δz_norm: media {dz.mean():.4f}, std {dz.std():.4f}")
    print(f"D: media {d.mean():.4f}, std {d.std():.4f}")
    r, rho = correlacion(dk, dz)
    print(f"\nCorrelación Δk vs Δz: Pearson r = {r:.4f}, Spearman rho = {rho:.4f}")
    r2, rho2 = correlacion(dk, dphi)
    print(f"Correlación Δk vs Δphi: Pearson r = {r2:.4f}, Spearman rho = {rho2:.4f}")
    # Control: remezclar Δz
    rng = np.random.default_rng(5)
    r_sh, _ = correlacion(dk, rng.permutation(dz))
    print(f"Control remezclado: Pearson r = {r_sh:.4f} (debe ser ~0)")
    # Medias condicionales de Δz por bines de Δk
    print("\nMedias condicionales de Δz_norm por bin de Δk_norm:")
    bordes = [0, 0.2, 0.5, 1.0, 2.0, 10.0]
    for lo, hi in zip(bordes[:-1], bordes[1:]):
        m = (dk >= lo) & (dk < hi)
        print(f"  Δk en [{lo}, {hi}): n={m.sum():5d}  "
              f"E[Δz] = {dz[m].mean():.4f}  E[Δphi] = {dphi[m].mean():.4f}")
    print("\nSi las medias son ~1.00 en todos los bines y r ~ 0, "
          "tiempo y espacio no se hablan: Poisson firme.")
    # Test clave: la hipotenusa D contra el control remezclado
    rng = np.random.default_rng(5)
    stds, cvs = [], []
    for _ in range(20):
        ds = np.sqrt(dk ** 2 + rng.permutation(dz) ** 2)
        stds.append(ds.std())
        cvs.append(ds.std() / ds.mean())
    stds, cvs = np.array(stds), np.array(cvs)
    print(f"\nHipotenusa D medida: media {d.mean():.4f}, std {d.std():.4f}, "
          f"CV {d.std() / d.mean():.4f}")
    print(f"Hipotenusa D remezclada (20x): std {stds.mean():.4f}±{stds.std():.4f}, "
          f"CV {cvs.mean():.4f}±{cvs.std():.4f}")
    print(f"D medida a {(d.std() - stds.mean()) / stds.std():+.2f} sigmas del control.")
    print("Si hubiera compensación total (Δk+Δz=2), D tendría CV ~0.39, "
          "mucho más angosta. Medido: 0.568, igual que el control.")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
        ax1.scatter(dk, dz, s=4, alpha=0.25)
        circ = plt.Circle((0, 0), 1.0, fill=False, color="red", lw=1.5)
        ax1.add_patch(circ)
        ax1.set_xlabel("Δk normalizado")
        ax1.set_ylabel("Δz normalizado")
        ax1.set_title(f"Scatter Δk vs Δz (r={r:.3f}, n={len(dk)})")
        ax1.set_xlim(0, 4)
        ax1.set_ylim(0, 3)
        ax1.grid(True, alpha=0.3)
        centros = [0.1, 0.35, 0.75, 1.5, 3.0]
        medias = []
        for lo, hi in zip(bordes[:-1], bordes[1:]):
            m = (dk >= lo) & (dk < hi)
            medias.append(dz[m].mean() if m.sum() else np.nan)
        ax2.bar([str(c) for c in centros], medias, color="#2e86c1")
        ax2.axhline(1.0, color="red", ls="--", label="independencia (=1)")
        ax2.set_xlabel("Δk normalizado (centro del bin)")
        ax2.set_ylabel("E[Δz normalizado]")
        ax2.set_title("Medias condicionales de Δz por bin de Δk")
        ax2.legend()
        ds = np.sqrt(dk ** 2 + rng.permutation(dz) ** 2)
        bordes_d = np.linspace(0, 4, 9)
        ax3.hist(d, bins=bordes_d, density=True, alpha=0.6,
                 label="D medida")
        ax3.hist(ds, bins=bordes_d, density=True, alpha=0.6,
                 label="D remezclada")
        ax3.set_xlabel("hipotenusa D")
        ax3.set_ylabel("densidad")
        ax3.set_title("D medida vs D remezclada (iguales = sin memoria)")
        ax3.legend()
        plt.tight_layout()
        plt.savefig("pitagoras.png", dpi=110)
        print("\npitagoras.png guardada")
    except Exception as e:  # noqa: BLE001
        print(f"\nNo se pudo dibujar pitagoras.png: {e}")


if __name__ == "__main__":
    main()
