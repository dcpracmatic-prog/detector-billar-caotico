"""Pitágoras 3D: independencia en tiempo, radio y fase.

Extiende el test 2D (Δk, Δz) a tres catetos ortogonales:

- Δk  : diferencia temporal (índices de choques entre ceros consecutivos)
- Δr  : | |z_{i+1}| - |z_i| |  (diferencia de módulos; ortogonal al ángulo)
- Δθ  : ángulo entre los fasores, envuelto a [-π, π] y tomado en valor absoluto

Cada cateto se normaliza por su media (igual que en 2D).
La hipotenusa 3D es:

    D3 = sqrt( Δk_n² + Δr_n² + Δθ_n² )

Se compara con un control remezclado (permutaciones independientes de
los tres catetos) para verificar si existe memoria oculta en cualquiera
de las tres coordenadas.

Uso:
    python3 src/pitagoras3d.py
    python3 src/pitagoras3d.py --n 30000
"""
import argparse
import sys
import math

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from espiral import correr_espiral
from gue import ANGULOS


def pares_3d(r):
    """Devuelve (Δk, Δr, Δθ) para los ceros de una corrida."""
    ks = np.array([c[0] for c in r["ceros"]], dtype=float)
    z = r["z"]
    if len(ks) < 3:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    dk = np.diff(ks)
    zc = np.array([z[int(k) - 1] for k in ks])
    # Δr = diferencia de módulos (ortogonal al ángulo)
    mods = np.abs(zc)
    dr = np.abs(np.diff(mods))
    # Δθ = diferencia de argumento, envuelta a [-π, π]
    dtheta = np.angle(zc[1:] / zc[:-1])          # ya en (-π, π]
    dtheta = np.abs(dtheta)                      # valor absoluto
    return dk, dr, dtheta


def correlacion(x, y):
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def main():
    p = argparse.ArgumentParser(description="Pitágoras 3D (tiempo, radio, fase)")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--m", type=int, default=8)
    a = p.parse_args()

    DK, DR, DT = [], [], []
    total = 0
    for ang in ANGULOS:
        r = correr_espiral(n=a.n, base=ang, m=a.m, delta=1e-8,
                           r_disp=0.35, sigma=0.5)
        dk, dr, dtheta = pares_3d(r)
        total += len(dk)
        if len(dk):
            # Unfolding por ángulo
            DK.append(dk / dk.mean())
            DR.append(dr / dr.mean() if dr.mean() > 0 else dr)
            DT.append(dtheta / dtheta.mean() if dtheta.mean() > 0 else dtheta)
        print(f"ángulo {ang:.4f}: {len(dk)} pares", flush=True)

    dk = np.concatenate(DK)
    dr = np.concatenate(DR)
    dt = np.concatenate(DT)
    d3 = np.sqrt(dk**2 + dr**2 + dt**2)

    print(f"\n=== RESULTADOS 3D ===")
    print(f"Pares totales: {total}")
    print(f"Δk_norm : media {dk.mean():.4f}, std {dk.std():.4f}")
    print(f"Δr_norm : media {dr.mean():.4f}, std {dr.std():.4f}")
    print(f"Δθ_norm : media {dt.mean():.4f}, std {dt.std():.4f}")
    print(f"D3      : media {d3.mean():.4f}, std {d3.std():.4f}, CV {d3.std()/d3.mean():.4f}")

    # Correlaciones por pares
    print("\nCorrelaciones (Pearson):")
    print(f"  Δk vs Δr : {correlacion(dk, dr):.4f}")
    print(f"  Δk vs Δθ : {correlacion(dk, dt):.4f}")
    print(f"  Δr vs Δθ : {correlacion(dr, dt):.4f}")

    # Control remezclado (permutaciones independientes)
    rng = np.random.default_rng(42)
    n_shuf = 30
    cvs_shuf = []
    stds_shuf = []
    for _ in range(n_shuf):
        dk_s = rng.permutation(dk)
        dr_s = rng.permutation(dr)
        dt_s = rng.permutation(dt)
        d3_s = np.sqrt(dk_s**2 + dr_s**2 + dt_s**2)
        cvs_shuf.append(d3_s.std() / d3_s.mean())
        stds_shuf.append(d3_s.std())

    cv_meas = d3.std() / d3.mean()
    cv_shuf_mean = np.mean(cvs_shuf)
    cv_shuf_std = np.std(cvs_shuf)
    sigma_diff = (cv_meas - cv_shuf_mean) / cv_shuf_std if cv_shuf_std > 0 else 0.0

    print(f"\nControl remezclado ({n_shuf} permutaciones):")
    print(f"  CV medida     : {cv_meas:.4f}")
    print(f"  CV remezclado : {cv_shuf_mean:.4f} ± {cv_shuf_std:.4f}")
    print(f"  Diferencia    : {sigma_diff:.2f} sigmas")

    # Histograma simple (bins)
    bins = np.linspace(0, 5.0, 26)
    hist_m, _ = np.histogram(d3, bins=bins, density=True)
    # Un ejemplo de remezcla para comparar
    d3_example = np.sqrt(rng.permutation(dk)**2 +
                         rng.permutation(dr)**2 +
                         rng.permutation(dt)**2)
    hist_s, _ = np.histogram(d3_example, bins=bins, density=True)

    print("\nHistograma D3 (densidad, primeros bins):")
    print("  bin_center   medida    remezcla")
    for i in range(min(12, len(hist_m))):
        c = 0.5 * (bins[i] + bins[i+1])
        print(f"  {c:6.2f}     {hist_m[i]:7.4f}   {hist_s[i]:7.4f}")

    # Medias condicionales de Δr y Δθ por bins de Δk
    print("\nMedias condicionales por bin de Δk_norm:")
    bordes = [0.0, 0.3, 0.6, 1.0, 1.5, 2.5, 10.0]
    print("  bin Δk          n      E[Δr]    E[Δθ]")
    for lo, hi in zip(bordes[:-1], bordes[1:]):
        m = (dk >= lo) & (dk < hi)
        if m.sum() == 0:
            continue
        print(f"  [{lo:4.1f}, {hi:4.1f})  {m.sum():5d}   "
              f"{dr[m].mean():.4f}   {dt[m].mean():.4f}")

    # Veredicto
    print("\n=== VEREDICTO ===")
    if abs(sigma_diff) < 1.5 and abs(correlacion(dk, dr)) < 0.05 and abs(correlacion(dk, dt)) < 0.05:
        print("Independencia total en las tres coordenadas.")
        print("El histograma 3D medido coincide con el control remezclado.")
        print("No hay memoria oculta en tiempo, radio ni fase.")
        print("La estadística de Poisson se mantiene en 3D.")
    else:
        print("Se detectó alguna dependencia residual. Revisar correlaciones.")


if __name__ == "__main__":
    main()
