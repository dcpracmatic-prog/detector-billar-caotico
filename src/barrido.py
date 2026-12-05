"""Barrido de semillas: parametrización sobre los valores semilla.

Semillas que se barren: ángulo base (16 del ensamble + pi/4),
radio del dispersor r, posición inicial, delta. Fijos: M=8,
sigma=0.5, umbral de cero 0.05.

Uso:
    python3 src/barrido.py            # barrido completo, ~1-2 min
    python3 src/barrido.py --n 5000  # rápido

Salida: barrido.csv con una fila por combinación, y en pantalla
las combinaciones que se salen de lo normal (los "interesantes"):
R lejos de 0.5, F lejos de 0.5, pool que crece, ceros que
desaparecen, o espiral que se va caminando.
"""
import argparse
import csv
import math
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from espiral import correr_espiral

ANGULOS = [
    0.432100000000000, 1.428394356158369, 1.990251345990919,
    5.009994925965566, 4.249033411174092, 2.457413781839525,
    2.091131581594794, 3.759284769695963, 1.173285491333398,
    4.227050891068932, 5.917521925323705, 1.559773826730817,
    5.961996111458747, 4.192376561720188, 0.602544499913779,
    2.776160498594735, 0.7853981633974483,
]
RADIOS = [0.20, 0.35, 0.45]
INICIOS = [(-0.7, 0.2), (0.5, 0.5), (0.8, -0.8)]


def main():
    p = argparse.ArgumentParser(description="Barrido de semillas")
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--delta", type=float, default=1e-8)
    a = p.parse_args()
    filas = []
    for ang in ANGULOS:
        for r in RADIOS:
            res = correr_espiral(n=a.n, base=ang, m=8, delta=a.delta,
                                 r_disp=r, sigma=0.5)
            filas.append(dict(
                angulo=ang, r=r, inicio="-0.7,0.2",
                emitidos=res["emitidos"], R=res["R"],
                F=res["F_media"], n_ceros=res["n_ceros"],
                ceros_por_1000=1000.0 * res["n_ceros"] / a.n,
                s_mod_max=res["s_mod_max"],
                z_media=res["z_media"]))
            print(f"ángulo {ang:.4f} r={r}: R={res['R']:.6f} "
                  f"F={res['F_media']:.6f} ceros={res['n_ceros']} "
                  f"|S|max={res['s_mod_max']:.2f} emit={res['emitidos']}",
                  flush=True)
    # Posición inicial, solo en el ángulo base y r=0.35
    for ini in INICIOS[1:]:
        res = correr_espiral(n=a.n, base=0.4321, m=8, delta=a.delta,
                             r_disp=0.35, sigma=0.5, inicio=ini)
        filas.append(dict(
            angulo=0.4321, r=0.35, inicio=f"{ini[0]},{ini[1]}",
            emitidos=res["emitidos"], R=res["R"],
            F=res["F_media"], n_ceros=res["n_ceros"],
            ceros_por_1000=1000.0 * res["n_ceros"] / a.n,
            s_mod_max=res["s_mod_max"],
            z_media=res["z_media"]))
        print(f"inicio {ini}: R={res['R']:.6f} F={res['F_media']:.6f} "
              f"ceros={res['n_ceros']} |S|max={res['s_mod_max']:.2f} "
              f"emit={res['emitidos']}", flush=True)
    with open("barrido.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    print(f"\n{len(filas)} combinaciones en barrido.csv")
    caos = [f for f in filas if f["emitidos"] > 0]
    print("\n--- Lo que se sale de lo normal ---")
    for f in caos:
        notas = []
        if abs(f["R"] - 0.5) > 0.005:
            notas.append(f"R desviado {f['R']:.6f}")
        if abs(f["F"] - 0.5) > 0.02:
            notas.append(f"F desviado {f['F']:.6f}")
        if f["n_ceros"] == 0:
            notas.append("sin ceros")
        if f["s_mod_max"] > 10.0:
            # No es que camine: a n=50,000 se queda en ~10.7. Es el
            # centro lejos por las ráfagas de la superposición.
            notas.append(f"espiral lejos del origen |S|max={f['s_mod_max']:.1f}")
        if notas:
            print(f"ángulo {f['angulo']:.4f} r={f['r']}: " + "; ".join(notas))
    reg = [f for f in filas if f["emitidos"] == 0]
    for f in reg:
        print(f"ángulo {f['angulo']:.4f} r={f['r']}: REGULAR, sin emisiones")
    rs = [f["R"] for f in caos]
    fs = [f["F"] for f in caos]
    cs = [f["ceros_por_1000"] for f in caos]
    print(f"\nCaóticos: {len(caos)}  R: min {min(rs):.6f} máx {max(rs):.6f}  "
          f"F: min {min(fs):.6f} máx {max(fs):.6f}  "
          f"ceros/1000: min {min(cs):.1f} máx {max(cs):.1f}")


if __name__ == "__main__":
    main()
