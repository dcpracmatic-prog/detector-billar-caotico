"""Superposición correlacionada, ipso facto.

Intención de fondo, en términos del propio algoritmo:
- "Ipso facto": nada le dice al algoritmo a dónde ir. Nadie le pone
  0.5 como objetivo. Los vectores entran cada pi choques con el
  círculo, se cancelan con su opuesto si lo hay, y R = cancelaciones
  / emitidos sale solo en 0.5. Es consecuencia, no consigna.
- "Superposición correlacionada": en vez de una sola trayectoria,
  corren M trayectorias a la vez, casi iguales al inicio
  (ángulo base + j*delta). No son independientes: comparten el
  mismo pool. Un vector emitido por cualquiera puede cancelarse
  con uno emitido por otra. Esa es la correlación.
- "La función de mínima acción dibuja la coherencia": la
  cancelación opuesta es el canal de mínima acción. Mientras
  corre, dibuja dos curvas en el mismo algoritmo:
    * C_fase(k) = |(1/M) suma_j v_j(k)|, coherencia de fase de
      las velocidades. Empieza en 1 y el caos la tira a ~1/sqrt(M).
    * R(k) = cancelaciones / emitidos hasta k. No se tira: se
      queda en 0.5. Esa es la coherencia que dibuja la mínima
      acción: el canal sigue coherente aunque las velocidades
      ya no lo estén.
"""
import math
import numpy as np

from sinai import paso


def correr_superposicion(n=20000, base=0.4321, m=8, delta=1e-4, r_disp=0.35):
    angs = [base + j * delta for j in range(m)]
    pos = [np.array([-0.7, 0.2], dtype=float) for _ in range(m)]
    vel = [np.array([math.cos(a), math.sin(a)], dtype=float) for a in angs]
    cont = [0.0] * m
    prox = [math.pi] * m
    pool = []
    emitidos = 0
    cancelaciones = 0
    fases = []  # fases de los vectores emitidos, en orden (Nicómaco)
    coh = np.zeros(n)
    rk = np.zeros(n)
    pool_tam = np.zeros(n, dtype=int)
    # F con los mismos pesos de Galperin que sinai.correr, por
    # trayectoria: w_k = n^2 - n + 2k - 1, F = suma(w_k * vx^2)/n^3.
    pesos = (n ** 2) - n + 2.0 * np.arange(1, n + 1) - 1.0
    f_sum = np.zeros(m)
    k_decoherencia = None
    for k in range(n):
        vs = []
        for j in range(m):
            pos[j], vel[j], disp = paso(pos[j], vel[j], r_disp)
            vs.append(vel[j].copy())
            f_sum[j] += pesos[k] * vel[j][0] ** 2
            if disp:
                cont[j] += 1.0
                if cont[j] >= prox[j]:
                    prox[j] += math.pi
                    v = vel[j] / math.sqrt(vel[j][0] ** 2 + vel[j][1] ** 2)
                    emitidos += 1
                    fases.append(float(math.atan2(v[1], v[0])))
                    mejor = None
                    mejor_dot = 0.0
                    for i, w in enumerate(pool):
                        d = v[0] * w[0] + v[1] * w[1]
                        if d < mejor_dot:
                            mejor_dot = d
                            mejor = i
                    if mejor is not None:
                        pool.pop(mejor)
                        cancelaciones += 1
                    else:
                        pool.append(v.copy())
        _m = np.mean(vs, axis=0)
        coh[k] = math.sqrt(_m[0] * _m[0] + _m[1] * _m[1])
        rk[k] = cancelaciones / emitidos if emitidos else 0.0
        pool_tam[k] = len(pool)
        if k_decoherencia is None and coh[k] < 0.5:
            k_decoherencia = k
    r = cancelaciones / emitidos if emitidos else 0.0
    return dict(
        n=n, base=base, m=m, delta=delta, r_disp=r_disp,
        emitidos=emitidos, cancelaciones=cancelaciones,
        pool_final=len(pool), R=r,
        # Identidad del pool, siempre exacta: R = 1/2 - pool/(2*emitidos).
        # No es una variable aparte (antes se calculaba dos veces con
        # dos nombres, R y R_identidad): R cerca de 0.5 equivale a
        # pool_final << emitidos.
        pool_max=int(pool_tam.max()),
        pool_media=float(np.mean(pool_tam)),
        F_media=float(np.mean(f_sum) / n ** 3),
        coh_inicial=float(coh[0]),
        coh_100=float(coh[99]),
        coh_media=float(np.mean(coh)),
        coh_rms=float(np.sqrt(np.mean(coh ** 2))),
        coh_final_media=float(np.mean(coh[-1000:])),
        # 1/sqrt(M) es el nivel RMS de M fases aleatorias, no un piso:
        # la media de |C| para fases aleatorias es menor, 0.3166 en M=8.
        coh_azar_rms=1.0 / math.sqrt(m),
        k_decoherencia=k_decoherencia,
        coh=coh, Rk=rk, fases=np.array(fases),
    )


def correr_nulo(n_emitidos, semilla=3):
    """Modelo nulo: vectores con ángulo uniforme aleatorio, misma
    regla de emisión cada pi y misma cancelación opuesta, sin billar.
    Si da el mismo R que el billar, R es estructura del mecanismo,
    no una ley propia de la dinámica del billar.
    """
    rng = np.random.default_rng(semilla)
    pool = []
    cancelaciones = 0
    for _ in range(n_emitidos):
        th = rng.uniform(0, 2 * math.pi)
        v = np.array([math.cos(th), math.sin(th)])
        mejor = None
        mejor_dot = 0.0
        for i, w in enumerate(pool):
            d = v[0] * w[0] + v[1] * w[1]
            if d < mejor_dot:
                mejor_dot = d
                mejor = i
        if mejor is not None:
            pool.pop(mejor)
            cancelaciones += 1
        else:
            pool.append(v.copy())
    return dict(emitidos=n_emitidos, cancelaciones=cancelaciones,
                pool_final=len(pool),
                R=cancelaciones / n_emitidos if n_emitidos else 0.0)
