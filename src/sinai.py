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
- Reproducibilidad: los productos punto y las normas se calculan con
  floats de Python (math.sqrt), no con np.dot/np.linalg.norm: BLAS
  redondea distinto según la compilación (Debian vs rueda PyPI) y el
  caos amplifica 1 ulp hasta cambiar los conteos enteros (1,389 en
  vez de 1,404 emitidos con la rueda PyPI).
"""
import math
import numpy as np


def paso(pos, vel, r_disp=0.35):
    """Un choque. Devuelve (pos, vel, es_dispersor).

    El paso es una involución exacta salvo redondeo: invertir la
    velocidad y dar un paso devuelve al estado anterior. Para eso:
    - si la partícula está sobre el dispersor y se mueve hacia
      dentro (eso pasa al invertir justo después de un rebote),
      refleja en el acto y sigue el paso con la velocidad reflejada;
    - si está sobre una pared y se mueve hacia fuera, refleja en
      el acto y sigue;
    - en una esquina (|tx - ty| ~ 0) se invierten las dos
      componentes, no una sola.
    Ninguno de estos casos ocurre en una corrida hacia adelante
    (tras un rebote la velocidad apunta hacia fuera del obstáculo),
    así que no cambian los resultados publicados.
    Casos límite que sí se arreglan aquí: componente de velocidad
    exactamente 0 (ángulo 0: antes daba -inf y la posición se iba
    a -inf/nan) y r_disp = 0 (sin dispersor: antes un rayo que
    pasara por el origen registraba un choque fantasma).
    """
    vel = np.array(vel, dtype=float)
    if r_disp > 0:
        # Reflexión inmediata sobre el dispersor (reversibilidad):
        # la partícula está sobre el círculo y se mueve hacia dentro.
        nrm_p = math.sqrt(pos[0] * pos[0] + pos[1] * pos[1])
        if nrm_p > 0 and abs(nrm_p - r_disp) < 1e-12 \
                and (pos[0] * vel[0] + pos[1] * vel[1]) < 0:
            normal = pos / nrm_p
            vel = vel - 2.0 * (vel[0] * normal[0] + vel[1] * normal[1]) * normal
    # Reflexión inmediata sobre pared (reversibilidad): la partícula
    # está sobre la pared y se mueve hacia fuera de la caja.
    for i in (0, 1):
        if abs(abs(pos[i]) - 1.0) < 1e-12 \
                and vel[i] * (1.0 if pos[i] > 0 else -1.0) > 0:
            vel[i] = -vel[i]
    if vel[0] > 0:
        tx = (1.0 - pos[0]) / vel[0]
    elif vel[0] < 0:
        tx = (-1.0 - pos[0]) / vel[0]
    else:
        tx = float("inf")
    if vel[1] > 0:
        ty = (1.0 - pos[1]) / vel[1]
    elif vel[1] < 0:
        ty = (-1.0 - pos[1]) / vel[1]
    else:
        ty = float("inf")
    t_pared = min(tx, ty)
    t_circ = float("inf")
    if r_disp > 0:
        b = 2.0 * (pos[0] * vel[0] + pos[1] * vel[1])
        c = (pos[0] * pos[0] + pos[1] * pos[1]) - r_disp ** 2
        disc = b ** 2 - 4 * c
        if disc > 0:
            t1 = (-b - math.sqrt(disc)) / 2.0
            if t1 > 1e-9:
                t_circ = t1
    if t_circ < t_pared:
        pos = pos + vel * t_circ
        normal = pos / math.sqrt(pos[0] * pos[0] + pos[1] * pos[1])
        vel = vel - 2.0 * (vel[0] * normal[0] + vel[1] * normal[1]) * normal
        return pos, vel, True
    pos = pos + vel * t_pared
    # Esquina: llega a x=±1 e y=±1 a la vez, se invierten las dos.
    # La tolerancia 1e-12 (relativa) cubre el casi-esquina por
    # redondeo (cos(pi/4) y sin(pi/4) difieren en 1 ulp): el error
    # que introduce es ~1e-12 en posición, despreciable, y evita
    # el paso de tiempo cero que antes se tragaba un choque.
    if abs(tx - ty) <= 1e-12 * max(1.0, abs(tx), abs(ty)):
        vel = -vel
    elif tx < ty:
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
                v = vel / math.sqrt(vel[0] * vel[0] + vel[1] * vel[1])
                emitidos += 1
                prox += math.pi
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
