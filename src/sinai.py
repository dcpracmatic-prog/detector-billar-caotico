"""Núcleo limpio: billar de Sinaí + Möbius-círculo + vector interno pi.

Reglas (medidas, no supuestas):
- Caja [-1, 1] x [-1, 1], dispersor circular de radio r en el centro.
- La partícula rebota en pared y en dispersor, |v| = 1, sin tiempo:
  todo se cuenta por choques k.
- Möbius es un círculo que cuenta primero por dentro y después
  por fuera. Su costura es el rayo y=0, x>0. Cada cruce de costura
  cambia de lado: interno (+1) -> externo (-1) -> interno...
- Cada vez que los choques con el círculo pasan un múltiplo de pi,
  entra 1 vector dentro del círculo (la velocidad tras el rebote).
  Si hay uno opuesto en el pool (producto punto < 0), se cancela
  con el más opuesto y salen los dos (canal de mínima acción).
- Función estable: R = cancelaciones / emitidos -> 1/2.
  emitidos = pool_final + 2*cancelaciones.
"""
import math
import numpy as np


def paso(pos, vel, r_disp=0.35):
    """Un choque. Devuelve (pos, vel, es_dispersor)."""
    tx = (1.0 - pos[0]) / vel[0] if vel[0] > 0 else (-1.0 - pos[0]) / vel[0]
    ty = (1.0 - pos[1]) / vel[1] if vel[1] > 0 else (-1.0 - pos[1]) / vel[1]
    t_pared = min(tx, ty)
    b = 2.0 * np.dot(pos, vel)
    c = np.dot(pos, pos) - r_disp ** 2
    disc = b ** 2 - 4 * c
    t_circ = float("inf")
    if disc > 0:
        t1 = (-b - math.sqrt(disc)) / 2.0
        if t1 > 1e-9:
            t_circ = t1
    if t_circ < t_pared:
        pos = pos + vel * t_circ
        normal = pos / np.linalg.norm(pos)
        vel = vel - 2.0 * np.dot(vel, normal) * normal
        return pos, vel, True
    pos = pos + vel * t_pared
    if tx < ty:
        vel[0] = -vel[0]
    else:
        vel[1] = -vel[1]
    return pos, vel, False


def correr(n=20000, angulo=0.4321, r_disp=0.35):
    """Corre n choques y devuelve todas las medidas."""
    pos = np.array([-0.7, 0.2], dtype=float)
    vel = np.array([math.cos(angulo), math.sin(angulo)], dtype=float)
    ex = np.zeros(n)
    es_disp = np.zeros(n, dtype=bool)
    lado = np.ones(n, dtype=int)
    cruces = 0
    phi_prev = math.atan2(pos[1], pos[0])
    cont = 0.0
    prox = math.pi
    emitidos = 0
    cancelaciones = 0
    pool = []
    for k in range(n):
        lado[k] = 1 if (cruces % 2 == 0) else -1
        pos, vel, disp = paso(pos, vel, r_disp)
        ex[k] = vel[0] ** 2
        es_disp[k] = disp
        phi = math.atan2(pos[1], pos[0])
        if (phi_prev > 0 and phi <= 0 and abs(phi) < 1.0) or \
           (phi_prev < 0 and phi >= 0 and abs(phi) < 1.0):
            cruces += 1
        phi_prev = phi
        if disp:
            cont += 1.0
            if cont >= prox:
                v = vel / np.linalg.norm(vel)
                emitidos += 1
                prox += math.pi
                mejor = None
                mejor_dot = 0.0
                for i, w in enumerate(pool):
                    d = float(np.dot(v, w))
                    if d < mejor_dot:
                        mejor_dot = d
                        mejor = i
                if mejor is not None:
                    pool.pop(mejor)
                    cancelaciones += 1
                else:
                    pool.append(v.copy())
    ks = np.arange(1, n + 1, dtype=float)
    pesos = (n ** 2) - n + 2.0 * ks - 1.0
    F = float(np.sum(pesos * ex) / n ** 3)
    R = cancelaciones / emitidos if emitidos else 0.0
    return dict(
        n=n, angulo=angulo, r_disp=r_disp,
        F=F, media_ex=float(np.mean(ex)),
        choques_dispersor=int(es_disp.sum()),
        cruces=cruces,
        lado_interno=float(np.mean(lado == 1)),
        emitidos=emitidos, cancelaciones=cancelaciones,
        pool_final=len(pool), R=R,
    )
