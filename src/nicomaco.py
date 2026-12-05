"""Nicómaco aplicado a la suma de fases.

La identidad de Nicómaco: n^3 = suma_{j=1}^{n} (n^2 - n + 2j - 1).
El peso w_{n,j} = n^2 - n + 2j - 1 es el mismo que ya usa F
(Galperin), pero aquí pesa FASES, no energías.

Dos formas naturales de adaptarlo a la espiral S_sigma:

1) Sustitución directa, normalizada por n^3:
   Z_Nic(n) = (1/n^3) suma_{j=1}^{n} e^{i phi_j} * w_{n,j}
   Los pesos suman exactamente n^3, así que Z_Nic es un promedio
   ponderado complejo: |Z_Nic| <= 1 siempre. Todos los choques
   pesan casi igual (~1/n) con una rampa lineal leve hacia los
   últimos. Es el peso temporal inverso de S_sigma: en S_0.5 el
   peso j^{-0.5} da más importancia a los primeros choques y
   apaga los tardíos; aquí todos pesan parecido y los últimos
   un poco más.

2) Combinado con el exponente sigma:
   S_Nic,sigma(n) = suma_{j=1}^{n} e^{i phi_j} * w_{n,j}^{-sigma}
   Cada término pesa ~n^{-1} con sigma = 0.5, así que la suma
   coherente (fases alineadas) es O(1). Pero con fases caóticas
   la suma es un paseo aleatorio de n pasos de ~1/n: |S| ~ 1/sqrt(n),
   igual que Z_Nic. El O(1) es el techo coherente, no el valor
   típico en caos. Además n aparece dentro de cada sumando: al
   cambiar n se recalculan todos los pesos desde j=1, no es
   incremental.

Lo que mide Z_Nic en la práctica: es un termómetro directo de
mezcla de fase. Si las fases están mezcladas, |Z_Nic| ~ 1/sqrt(n)
y colapsa al origen. Si tienen media no nula (constantes o
sesgadas), |Z_Nic| converge a |<e^{i phi}>| != 0 y se queda lejos
del centro. Ojo honesto: Z_Nic es casi el promedio simple, la
rampa de Nicómaco solo lo corrige en O(1/n); y si la media de las
fases es cero (por ejemplo, la órbita regular de pi/4, que cicla
4 fases cuya media es 0), Z_Nic colapsa igual que en caos: mide
la media del fasor, no el caos en sí. En pi/4 el colapso es
incluso exacto, |Z_Nic| = sqrt(2)/n^2 (pendiente -2): las 4
fases se cancelan en cada ciclo y solo queda el residuo del
gradiente de pesos.
"""
import argparse
import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sinai import paso


def pesos_nicomaco(n):
    """w_j = n^2 - n + 2j - 1, j = 1..n. Suman exactamente n^3."""
    return (n ** 2) - n + 2.0 * np.arange(1, n + 1) - 1.0


def z_nic(fases):
    """Promedio ponderado de Nicómaco de los fasores e^{i phi}.

    Devuelve (Z, Z_simple): Z con pesos de Nicómaco, Z_simple con
    peso uniforme 1/n. La diferencia entre ambos es O(1/n)."""
    fases = np.asarray(fases, dtype=float)
    n = len(fases)
    if n == 0:
        return 0j, 0j
    v = np.exp(1j * fases)
    w = pesos_nicomaco(n)
    z = complex(np.sum(w * v)) / n ** 3
    return z, complex(np.mean(v))


def s_nic_sigma(fases, sigma=0.5):
    """Suma con pesos de Nicómaco elevados a -sigma."""
    fases = np.asarray(fases, dtype=float)
    n = len(fases)
    if n == 0:
        return 0j
    v = np.exp(1j * fases)
    w = pesos_nicomaco(n)
    return complex(np.sum(v * w ** (-sigma)))


def s_sigma(fases, sigma=0.5):
    """La espiral original: suma e^{i phi_j} * j^{-sigma}."""
    fases = np.asarray(fases, dtype=float)
    n = len(fases)
    if n == 0:
        return 0j
    v = np.exp(1j * fases)
    j = np.arange(1, n + 1, dtype=float)
    return complex(np.sum(v * j ** (-sigma)))


def _medir_en_puntos(fases, puntos):
    """Mide |Z_Nic|, |Z_simple|, |S_0.5| y |S_Nic,0.5| en cada punto."""
    out = []
    for p in puntos:
        if p > len(fases) or p < 1:
            continue
        f = fases[:p]
        z, zs = z_nic(f)
        out.append(dict(
            n=p,
            z_nic=abs(z),
            z_simple=abs(zs),
            s_sigma=abs(s_sigma(f, 0.5)),
            s_nic_sigma=abs(s_nic_sigma(f, 0.5)),
        ))
    return out


def correr_nicomaco(n=20000, base=0.4321, m=8, delta=1e-8, r_disp=0.35,
                    sigma=0.5, puntos=None, inicio=(-0.7, 0.2)):
    """Corre la superposición, guarda las fases emitidas en orden y
    mide Z_Nic en cada punto de emisión."""
    angs = [base + j * delta for j in range(m)]
    pos = [np.array(inicio, dtype=float) for _ in range(m)]
    vel = [np.array([math.cos(a), math.sin(a)], dtype=float) for a in angs]
    cont = [0.0] * m
    prox = [math.pi] * m
    fases = []
    for _ in range(n):
        for j in range(m):
            pos[j], vel[j], disp = paso(pos[j], vel[j], r_disp)
            if disp:
                cont[j] += 1.0
                if cont[j] >= prox[j]:
                    prox[j] += math.pi
                    fases.append(float(math.atan2(vel[j][1], vel[j][0])))
    fases = np.array(fases)
    if puntos is None:
        puntos = [100, 500, 1000, 2000, 5000, 10000, len(fases)]
    med = _medir_en_puntos(fases, sorted(set(puntos)))
    # Pendiente log-log de |Z_Nic| contra n: -0.5 si colapsa como 1/sqrt(n).
    xs = np.log([d["n"] for d in med if d["z_nic"] > 0])
    ys = np.log([d["z_nic"] for d in med if d["z_nic"] > 0])
    pendiente = float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 3 else float("nan")
    return dict(n=n, base=base, m=m, delta=delta, r_disp=r_disp,
                emitidos=len(fases), fases=fases, medidas=med,
                pendiente=pendiente,
                z_nic_final=med[-1]["z_nic"] if med else 0.0,
                s_sigma_final=med[-1]["s_sigma"] if med else 0.0)


def correr_nicomaco_colisiones(n=20000, base=0.4321, r_disp=0.35,
                               puntos=None, inicio=(-0.7, 0.2)):
    """Z_Nic con la fase de la velocidad en CADA choque (no solo en
    las emisiones). Sirve para la órbita regular de pi/4, que no
    emite nada: su velocidad cicla 4 fases cuya media es 0."""
    pos = np.array(inicio, dtype=float)
    vel = np.array([math.cos(base), math.sin(base)], dtype=float)
    fases = []
    for _ in range(n):
        pos, vel, _ = paso(pos, vel, r_disp)
        fases.append(float(math.atan2(vel[1], vel[0])))
    fases = np.array(fases)
    if puntos is None:
        puntos = [100, 500, 1000, 2000, 5000, 10000, 20000]
    med = _medir_en_puntos(fases, sorted(set(puntos)))
    xs = np.log([d["n"] for d in med if d["z_nic"] > 0])
    ys = np.log([d["z_nic"] for d in med if d["z_nic"] > 0])
    pendiente = float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 3 else float("nan")
    return dict(n=n, base=base, r_disp=r_disp, fases=fases, medidas=med,
                pendiente=pendiente,
                z_nic_final=med[-1]["z_nic"] if med else 0.0)


def control_fases(tipo, n, semilla=3):
    """Series de fases sintéticas: 'constante', 'sesgado' (uniforme
    en [-0.3, 0.3], media del fasor ~0.985), 'azar' (uniforme)."""
    rng = np.random.default_rng(semilla)
    if tipo == "constante":
        return np.full(n, 0.7)
    if tipo == "sesgado":
        return rng.uniform(-0.3, 0.3, size=n)
    return rng.uniform(0, 2 * math.pi, size=n)


def main():
    p = argparse.ArgumentParser(description="Nicómaco aplicado a la suma de fases")
    p.add_argument("--angulo", type=float, default=0.4321)
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--r", type=float, default=0.35)
    p.add_argument("--m", type=int, default=8)
    p.add_argument("--delta", type=float, default=1e-8)
    a = p.parse_args()
    r = correr_nicomaco(n=a.n, base=a.angulo, m=a.m, delta=a.delta, r_disp=a.r)
    print(f"Ángulo base: {r['base']}  n: {r['n']}  M: {r['m']}  "
          f"emitidos: {r['emitidos']}")
    print("    n   |Z_Nic|  |Z_simple|  |S_0.5|  |S_Nic,0.5|  1/sqrt(n)")
    for d in r["medidas"]:
        print(f"{d['n']:6d}  {d['z_nic']:.4f}   {d['z_simple']:.4f}    "
              f"{d['s_sigma']:7.3f}   {d['s_nic_sigma']:7.4f}   "
              f"{1 / math.sqrt(d['n']):.4f}")
    print(f"Pendiente log-log de |Z_Nic|: {r['pendiente']:.3f} "
          f"(esperado -0.5 en caos)")


if __name__ == "__main__":
    main()
