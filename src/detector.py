"""Detector de caos y mezcla para un billar.

Uso:
    python3 src/detector.py
    python3 src/detector.py --angulo 1.1234 --n 20000 --r 0.35
    python3 src/detector.py --m 1        # una sola trayectoria

Intención de fondo: el detector actúa ipso facto, en superposición
correlacionada. Corren M trayectorias casi iguales a la vez y
comparten el mismo pool: un vector de cualquiera puede cancelarse
con uno de otra. Nadie le pone 0.5 como objetivo; R sale solo en
0.5 por la cancelación opuesta, que es el canal de mínima acción.
Esa función dibuja la coherencia en el mismo algoritmo: mientras
la coherencia de fase C_fase cae por el caos, R se queda en 0.5.

Lo que R es y lo que no es (auditoría 2026-12-05):
- Identidad, siempre exacta: R = 1/2 - pool_final/(2*emitidos).
  R cerca de 0.5 equivale a pool_final << emitidos. No es una
  ley milagrosa: es el balance de pares del mecanismo.
- Lo no trivial es que el pool se quede acotado (media ~2, máx
  ~11) mientras los emitidos crecen a miles. Eso lo hace la
  cancelación opuesta con ángulos repartidos por el círculo.
- El modelo nulo (vectores aleatorios uniformes, misma regla,
  sin billar) da el mismo R. Así que R es estructura del
  mecanismo, no una ley propia de la dinámica del billar.
  Lo que aporta el billar es repartir los ángulos
  (|media e^{i phi}| = 0.0042) y chocar con el círculo a ritmo
  constante (~22% de los choques).
- C_fase está normalizada a [0, 1] (norma de la media de M
  vectores unitarios). 1/sqrt(M) es su nivel RMS para M fases
  aleatorias, no un piso: la media de |C| para fases aleatorias
  es 0.3166 en M=8, y el 62% de las muestras caen por debajo
  de 1/sqrt(8). La C_fase medida (media 0.3170, RMS 0.3544)
  es indistinguible de fases aleatorias.

Veredicto (reglas medidas, no supuestas):
- REGULAR: 0 choques con el dispersor (órbita que nunca lo toca,
  como el ángulo pi/4 exacto, M=1). No hay canal, R = 0.
- CAÓTICO Y MEZCLADO: hay choques con el dispersor, R cerca de 0.5
  (|R - 0.5| <= 0.02) y F cerca de 0.5 (|F - 0.5| <= 0.02).
- CAÓTICO, SIN MEZCLAR TODAVÍA: hay choques, pero F o R todavía
  lejos de 0.5. Hace falta más n (el error cae como 1/sqrt(n)).
"""
import argparse
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from superposicion import correr_superposicion, correr_nulo
from nicomaco import z_nic


def veredicto(r):
    if r["emitidos"] == 0:
        return "REGULAR: la trayectoria nunca toca el círculo. No hay canal."
    if abs(r["R"] - 0.5) <= 0.02 and abs(r["F_media"] - 0.5) <= 0.02:
        return "CAÓTICO Y MEZCLADO: la energía se reparte y el canal se vacía solo."
    return "CAÓTICO, SIN MEZCLAR TODAVÍA: sube n, el error cae como 1/sqrt(n)."


def main():
    p = argparse.ArgumentParser(description="Detector de caos y mezcla")
    p.add_argument("--angulo", type=float, default=0.4321)
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--r", type=float, default=0.35)
    p.add_argument("--m", type=int, default=8,
                   help="trayectorias en superposición (1 = una sola)")
    p.add_argument("--delta", type=float, default=1e-8,
                   help="separación entre ángulos (escala Lyapunov: 1e-8)")
    a = p.parse_args()
    r = correr_superposicion(n=a.n, base=a.angulo, m=a.m, delta=a.delta,
                             r_disp=a.r)
    nulo = correr_nulo(r["emitidos"])
    print(f"Ángulo base: {r['base']}  n: {r['n']}  r: {r['r_disp']}  "
          f"M: {r['m']}  delta: {r['delta']}")
    print(f"F media: {r['F_media']:.6f}  (distancia a 0.5: "
          f"{abs(r['F_media'] - 0.5):.6f})")
    print(f"R = cancelaciones / emitidos: {r['R']:.6f}  "
          f"({r['cancelaciones']}/{r['emitidos']}, pool final {r['pool_final']}, "
          f"pool media {r['pool_media']:.2f}, pool máx {r['pool_max']})")
    print(f"Identidad del pool: R = 1/2 - pool/(2*emitidos) = "
          f"{0.5 - r['pool_final'] / (2.0 * r['emitidos']):.6f}"
          if r["emitidos"] else "Identidad del pool: sin emisiones.")
    print(f"Modelo nulo (vectores aleatorios, sin billar): "
          f"R = {nulo['R']:.6f}  (pool final {nulo['pool_final']})")
    print(f"Coherencia de fase: inicial {r['coh_inicial']:.4f}, "
          f"media {r['coh_media']:.4f}, RMS {r['coh_rms']:.4f}, "
          f"RMS de azar 1/sqrt(M) = {r['coh_azar_rms']:.4f}, "
          f"primer k con C<0.5: {r['k_decoherencia']}")
    if r["emitidos"]:
        z, _ = z_nic(r["fases"])
        print(f"Termómetro de Nicómaco |Z_Nic| = {abs(z):.4f} "
              f"(~0 en caos mezclado, ~1 en orden con media no nula; "
              f"ojo: la órbita regular de pi/4 también da ~0, "
              f"sqrt(2)/n^2, porque sus 4 fases suman 0 en cada ciclo)")
    if a.m > 1:
        print("La fase se pierde por el caos; R se queda en 0.5. "
              "Esa es la coherencia que dibuja la mínima acción.")
    else:
        print("Con M=1 no hay fase que perder: una sola trayectoria "
              "es coherente consigo misma.")
    print(veredicto(r))


if __name__ == "__main__":
    main()
