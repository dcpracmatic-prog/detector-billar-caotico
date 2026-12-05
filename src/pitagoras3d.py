"""Pitágoras 3D: independencia en tiempo, radio y fase — versión reformulada.

Toma pares de ceros consecutivos y mide tres catetos:

- Δk : diferencia temporal (índices de choques entre ceros consecutivos)
- Δr : | |z_{i+1}| - |z_i| |  (diferencia de módulos)
- Δθ : |arg(z_{i+1} / z_i)| envuelto a [0, pi]  (ángulo entre los fasores)

Cada cateto se normaliza por su media por ángulo (unfolding), así que
cada cateto normalizado tiene media 1 POR CONSTRUCCIÓN, no por medición.

CLASIFICACIÓN DE LAS CANTIDADES (esta es la reforma)
====================================================
INDEPENDIENTES (lo único que el test puede aportar):
  (a) Las tres marginales, descritas por su std. Sus valores NO son
      descubrimientos: cada uno es una consecuencia de una ley ya
      establecida en otra parte del proyecto (ver abajo). Aquí solo se
      comprueba que se cumplen (chequeo de consistencia).
  (b) Las tres correlaciones por pares — corr(Δk,Δr), corr(Δk,Δθ),
      corr(Δr,Δθ) — con su error estándar 1/sqrt(N-3). ESTA es la
      evidencia independiente del test: miden la estructura de
      dependencia entre las coordenadas, que ninguna marginal fija.

DERIVADAS (funciones deterministas de lo anterior; no aportan
información independiente y van solo al apéndice):
  - D3 = sqrt(Δk² + Δr² + Δθ²): función determinista de los tres
    catetos. Su media, su std y su CV = std/media son funcionales de
    la ley conjunta de (Δk, Δr, Δθ); bajo independencia, la ley de D3
    queda fijada por las tres marginales.
  - Control remezclado de CV(D3): permuta los catetos de forma
    independiente y compara el CV. Es OTRA estadística del MISMO
    contraste (la hipótesis nula es la misma que la de las
    correlaciones: independencia). Añade robustez como chequeo global,
    pero no es una medición independiente: su valor está determinado
    por los catetos.
  - Medias condicionales E[Δr|Δk en bin], E[Δθ|Δk en bin]: bajo
    independencia E[Δr|Δk] = E[Δr]; que sean planas es la misma
    afirmación que corr(Δk,Δr) = 0, vista por bins. Segunda vista de
    las mismas correlaciones.
  - Histograma de D3: distribución de una función determinista de los
    catetos; fijada por las marginales más la estructura de dependencia.

ÁLGEBRA DE LAS PREDICCIONES MARGINALES (por qué los std no son nuevos)
----------------------------------------------------------------------
- std(Δk_norm) = 1. Los espaciados Δk son exponenciales (Poisson, ya
  establecido en gue.py: varianza de los espaciados normalizados
  0.9957 ≈ 1). Una exponencial tiene std = media, luego al normalizar
  por la media el std es 1 exactamente.
- std(Δθ_norm) = 1/sqrt(3) = 0.5774. Δθ es el ángulo entre dos fasores
  casi cero: uniforme en [0, pi] POR CONSTRUCCIÓN (el argumento de un
  cociente de dos fasores con fase uniforme es uniforme). Una
  uniforme en [0, pi] tiene media pi/2 y std pi/(2*sqrt(3)); al
  normalizar por la media el std es 1/sqrt(3). No es un descubrimiento,
  es una consecuencia de la definición de Δθ.
- std(Δr_norm) = 0.7475 (Monte Carlo, verificado). |z| es Rayleigh
  con sigma = 0.25 (M = 8) y los módulos en los ceros siguen la
  densidad del mínimo local, g(x) ∝ f(x)·(1-F(x))² en [0, 0.05], con
  f, F densidad y acumulada de Rayleigh. Para X, Y independientes con
  densidad g, std(|X-Y|)/media(|X-Y|) = 0.7475. El valor medido en el
  billar (0.7472) coincide dentro del error de muestreo.

Consecuencia: lo único que el test 3D puede decir que no esté ya en
gue.py + la ley de Rayleigh es si las tres coordenadas son
independientes entre sí. Eso lo dicen las tres correlaciones por
pares, y nada más.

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

# Predicciones marginales (ver docstring): std de cada cateto normalizado.
PRED_STD = {
    "dk": 1.0,              # espaciados exponenciales: std = media
    "dr": 0.7475,           # Rayleigh + densidad de mínimo local (Monte Carlo)
    "dt": 1.0 / math.sqrt(3),  # uniforme en [0, pi]: std/media = 1/sqrt(3)
}

# Umbrales del veredicto (sobre las cantidades independientes).
UMBRAL_CORR = 0.06   # |correlación| máxima admitida (ver tests)
UMBRAL_STD = 0.03    # |std medido - predicho| máximo admitido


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


def error_estandar_corr(n):
    """Error estándar de una correlación bajo la nula (r = 0): 1/sqrt(n-3)."""
    return 1.0 / math.sqrt(max(n - 3, 1))


def recolectar(n=20000, m=8, verbose=True):
    """Corre el ensamble de 16 ángulos y devuelve los tres catetos
    normalizados por ángulo (unfolding), concatenados."""
    DK, DR, DT = [], [], []
    total = 0
    for ang in ANGULOS:
        r = correr_espiral(n=n, base=ang, m=m, delta=1e-8,
                           r_disp=0.35, sigma=0.5)
        dk, dr, dtheta = pares_3d(r)
        total += len(dk)
        if len(dk):
            # Unfolding por ángulo: media 1 por construcción.
            DK.append(dk / dk.mean())
            DR.append(dr / dr.mean() if dr.mean() > 0 else dr)
            DT.append(dtheta / dtheta.mean() if dtheta.mean() > 0 else dtheta)
        if verbose:
            print(f"ángulo {ang:.4f}: {len(dk)} pares", flush=True)
    return (np.concatenate(DK), np.concatenate(DR),
            np.concatenate(DT), total)


def analizar_3d(dk, dr, dt, n_shuf=30, seed=42):
    """Separa lo independiente de lo derivado.

    Devuelve un dict con dos bloques:
      "independiente": marginales (std + predicción) y las tres
          correlaciones por pares con su error estándar y su z.
      "derivado": D3 y su CV, el control remezclado, el histograma y
          las medias condicionales (todo función de los catetos).
    """
    n = len(dk)
    se_corr = error_estandar_corr(n)
    # SE aproximado de un std muestral: s/sqrt(2N) (orden de magnitud;
    # solo se usa para expresar la distancia en sigmas).
    se_std = lambda s: s / math.sqrt(2.0 * n)

    marginales = {}
    for nombre, x, clave in (("Δk", dk, "dk"), ("Δr", dr, "dr"),
                             ("Δθ", dt, "dt")):
        pred = PRED_STD[clave]
        marginales[nombre] = {
            "media": float(x.mean()),   # 1 por construcción (unfolding)
            "std": float(x.std()),
            "predicho": pred,
            "z": (float(x.std()) - pred) / se_std(float(x.std())),
        }

    pares = [(dk, dr, "Δk-Δr"), (dk, dt, "Δk-Δθ"), (dr, dt, "Δr-Δθ")]
    correlaciones = {}
    for x, y, nombre in pares:
        r = correlacion(x, y)
        correlaciones[nombre] = {"r": r, "se": se_corr, "z": r / se_corr}

    # --- Bloque derivado: D3 es función determinista de los catetos. ---
    d3 = np.sqrt(dk ** 2 + dr ** 2 + dt ** 2)
    cv_med = float(d3.std() / d3.mean())
    rng = np.random.default_rng(seed)
    cvs_shuf = []
    for _ in range(n_shuf):
        ds = np.sqrt(rng.permutation(dk) ** 2 + rng.permutation(dr) ** 2
                     + rng.permutation(dt) ** 2)
        cvs_shuf.append(ds.std() / ds.mean())
    cvs_shuf = np.array(cvs_shuf)
    cv_shuf_mean = float(cvs_shuf.mean())
    cv_shuf_std = float(cvs_shuf.std())
    sigma_diff = ((cv_med - cv_shuf_mean) / cv_shuf_std
                  if cv_shuf_std > 0 else 0.0)

    bins = np.linspace(0, 5.0, 26)
    hist_m, _ = np.histogram(d3, bins=bins, density=True)
    d3_ejemplo = np.sqrt(rng.permutation(dk) ** 2 +
                         rng.permutation(dr) ** 2 +
                         rng.permutation(dt) ** 2)
    hist_s, _ = np.histogram(d3_ejemplo, bins=bins, density=True)

    bordes = [0.0, 0.3, 0.6, 1.0, 1.5, 2.5, 10.0]
    cond = []
    for lo, hi in zip(bordes[:-1], bordes[1:]):
        m = (dk >= lo) & (dk < hi)
        if m.sum() == 0:
            continue
        cond.append({"bin": (lo, hi), "n": int(m.sum()),
                     "E_dr": float(dr[m].mean()),
                     "E_dt": float(dt[m].mean())})

    # Veredicto: solo sobre las cantidades independientes.
    ok_corr = all(abs(c["r"]) < UMBRAL_CORR
                  for c in correlaciones.values())
    ok_std = all(abs(mg["std"] - mg["predicho"]) < UMBRAL_STD
                 for mg in marginales.values())
    veredicto = ok_corr and ok_std

    return {
        "n_pares": n,
        "marginales": marginales,
        "correlaciones": correlaciones,
        "veredicto": veredicto,
        "derivado": {
            "d3_media": float(d3.mean()),
            "d3_std": float(d3.std()),
            "d3_cv": cv_med,
            "cv_shuf_media": cv_shuf_mean,
            "cv_shuf_std": cv_shuf_std,
            "sigma_diff": float(sigma_diff),
            "hist_bins": bins,
            "hist_medido": hist_m,
            "hist_remezcla": hist_s,
            "condicionales": cond,
        },
    }


def main():
    p = argparse.ArgumentParser(description="Pitágoras 3D (tiempo, radio, fase)")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--m", type=int, default=8)
    a = p.parse_args()

    dk, dr, dt, total = recolectar(n=a.n, m=a.m)
    res = analizar_3d(dk, dr, dt)

    print(f"\n=== MEDICIONES INDEPENDIENTES ({res['n_pares']} pares) ===")
    print("Medias = 1 por construcción (unfolding por ángulo).")
    print("  cateto   std medido   predicho    z (SE aprox.)")
    for nombre, mg in res["marginales"].items():
        print(f"  {nombre:6s}   {mg['std']:.4f}      {mg['predicho']:.4f}   "
              f"{mg['z']:+.2f}")
    print("  (std Δk=1: espaciados exponenciales; std Δr=0.7475: ley de "
          "Rayleigh;")
    print("   std Δθ=1/sqrt(3): uniforme en [0,pi] por definición. "
          "Chequeos, no descubrimientos.)")
    print("\nCorrelaciones por pares (SE = 1/sqrt(N-3) = "
          f"{list(res['correlaciones'].values())[0]['se']:.4f}):")
    for nombre, c in res["correlaciones"].items():
        print(f"  {nombre}: r = {c['r']:+.4f}   z = {c['z']:+.2f}")

    print("\n=== VEREDICTO (solo cantidades independientes) ===")
    if res["veredicto"]:
        print("Independencia total en las tres coordenadas.")
        print("Las tres correlaciones son cero dentro del error, y las")
        print("tres marginales coinciden con sus predicciones.")
        print("La estadística de Poisson se mantiene en 3D.")
    else:
        print("Se detectó alguna dependencia residual. Revisar correlaciones.")

    d = res["derivado"]
    print("\n=== APÉNDICE — CANTIDADES DERIVADAS "
          "(no aportan información independiente) ===")
    print("D3 = sqrt(Δk² + Δr² + Δθ²) es función determinista de los catetos.")
    print(f"D3: media {d['d3_media']:.4f}, std {d['d3_std']:.4f}, "
          f"CV {d['d3_cv']:.4f}")
    print(f"Control remezclado (30 permutaciones): CV {d['cv_shuf_media']:.4f} "
          f"± {d['cv_shuf_std']:.4f}; diferencia {d['sigma_diff']:.2f} sigmas")
    print("(El control remezclado contrasta la MISMA hipótesis nula que "
          "las correlaciones.)")
    print("\nHistograma D3 (densidad, primeros bins):")
    print("  bin_center   medida    remezcla")
    for i in range(min(12, len(d["hist_medido"]))):
        c = 0.5 * (d["hist_bins"][i] + d["hist_bins"][i + 1])
        print(f"  {c:6.2f}     {d['hist_medido'][i]:7.4f}   "
              f"{d['hist_remezcla'][i]:7.4f}")
    print("\nMedias condicionales por bin de Δk_norm "
          "(segunda vista de corr(Δk,Δr) y corr(Δk,Δθ)):")
    print("  bin Δk          n      E[Δr]    E[Δθ]")
    for fila in d["condicionales"]:
        lo, hi = fila["bin"]
        print(f"  [{lo:4.1f}, {hi:4.1f})  {fila['n']:5d}   "
              f"{fila['E_dr']:.4f}   {fila['E_dt']:.4f}")


if __name__ == "__main__":
    main()
