"""La espiral zeta del detector.

Inspiración: el vídeo de la espiral zeta. Allí se ve:
- eta(s) = 1/(1 - 2^(1-s)) * (1 - 1/2^s + 1/3^s - 1/4^s + ...):
  una serie alternada, términos que se cancelan.
- zeta(sigma + i t) dibuja una espiral en el plano complejo al
  crecer t; cada vez que pasa por el origen hay un cero.
  En el vídeo: sigma = 0.51 (fuera de la línea), t = 42.00,
  min|zeta| = 0.008, y los ceros marcados en t = 14.13, 21.02,
  25.01, 30.42, 32.94, 37.59, 40.92...
- Abajo, |zeta(sigma + i t)| contra t, con los ceros en rojo.

El mapa a nuestro algoritmo, medido, no supuesto:
- La serie alternada es nuestro pool: vectores que entran cada
  pi choques y se cancelan con su opuesto.
- La espiral es S_sigma(k) = suma de los vectores emitidos con
  peso j^(-sigma). sigma es un dial real: con sigma = 0 la
  espiral se va caminando (|S| máx 79.2); con sigma = 0.5, la
  línea crítica, se queda dando vueltas en un punto (|S| máx
  6.01, final 4.81); con sigma = 0.51, el valor del vídeo,
  máx 5.85, final 4.74; con sigma = 1.0, máx 2.74.
- Los "ceros" son los mínimos locales de |z(k)|, donde
  z(k) = (1/M) suma_j v_j(k) es el fasor medio. Medido, M=8,
  n=20,000: 375 ceros por debajo de 0.05, los primeros en
  k = 112 (|z| = 0.030), 123 (0.0078), 241, 271, 288, 294.
  El segundo, 0.0078, es del orden del min|zeta| = 0.008 del
  vídeo. Es una coincidencia de escala, no una prueba de nada.
- El pool vacío es el cero exacto del canal: el residuo es 0
  en 3,079 de 20,000 choques (15.4%).

Límites honestos: esto es una analogía de diagnóstico, no una
afirmación sobre la hipótesis de Riemann. Nuestros "ceros" son
mínimos de |z(k)|, no ceros de zeta. sigma es un exponente de
peso que elegimos, no el sigma de Riemann. Lo que sí mide es
lo mismo que el vídeo muestra: si la espiral se queda dando
vueltas cerca de un punto (en la línea) o se va caminando
(fuera de la línea). El control sesgado (ángulos en [-0.3, 0.3])
se va caminando: |S|/emitidos = 0.985, cero ceros.
"""
import argparse
import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sinai import paso


def correr_espiral(n=20000, base=0.4321, m=8, delta=1e-8, r_disp=0.35,
                   sigma=0.5, umbral_cero=0.05, inicio=(-0.7, 0.2)):
    angs = [base + j * delta for j in range(m)]
    pos = [np.array(inicio, dtype=float) for _ in range(m)]
    vel = [np.array([math.cos(a), math.sin(a)], dtype=float) for a in angs]
    cont = [0.0] * m
    prox = [math.pi] * m
    pool = []
    emitidos = 0
    cancelaciones = 0
    z = np.zeros(n, dtype=complex)
    s_sig = []
    sx = sy = 0.0
    # Espiral domesticada (detector corregido): los vectores emitidos
    # se agrupan en bloques de M emisiones consecutivas y se suma el
    # vector promedio de cada bloque, con peso (nº de bloque)^(-sigma).
    # Eso quita la correlación artificial de la ráfaga: las M
    # trayectorias casi iguales emiten vectores casi iguales, y la
    # suma cruda los cuenta M veces. El bloque final incompleto se
    # descarta. Con M=1 cada bloque es un solo vector y la
    # domesticada es idéntica a la cruda.
    s_dom = []
    dx = dy = 0.0
    t_bloques = 0
    bloque = []
    rafaga = []
    pool_vacio = 0
    pool_tam = np.zeros(n, dtype=int)
    f_pesos = (n ** 2) - n + 2.0 * np.arange(1, n + 1) - 1.0
    f_sum = np.zeros(m)
    for k in range(n):
        vs = []
        emitidos_paso = []
        for j in range(m):
            pos[j], vel[j], disp = paso(pos[j], vel[j], r_disp)
            vs.append(vel[j].copy())
            f_sum[j] += f_pesos[k] * vel[j][0] ** 2
            if disp:
                cont[j] += 1.0
                if cont[j] >= prox[j]:
                    prox[j] += math.pi
                    v = vel[j] / math.sqrt(vel[j][0] ** 2 + vel[j][1] ** 2)
                    emitidos += 1
                    emitidos_paso.append(v)
                    w = emitidos ** (-sigma) if sigma > 0 else 1.0
                    sx += w * v[0]
                    sy += w * v[1]
                    s_sig.append(complex(sx, sy))
                    mejor = None
                    mejor_dot = 0.0
                    for i, ww in enumerate(pool):
                        d = v[0] * ww[0] + v[1] * ww[1]
                        if d < mejor_dot:
                            mejor_dot = d
                            mejor = i
                    if mejor is not None:
                        pool.pop(mejor)
                        cancelaciones += 1
                    else:
                        pool.append(v.copy())
        if emitidos_paso:
            rafaga.append(len(emitidos_paso))
        for v_paso in emitidos_paso:
            bloque.append(v_paso)
            if len(bloque) == m:
                t_bloques += 1
                w_dom = t_bloques ** (-sigma) if sigma > 0 else 1.0
                vm = np.mean(bloque, axis=0)
                dx += w_dom * vm[0]
                dy += w_dom * vm[1]
                s_dom.append(complex(dx, dy))
                bloque = []
        mv = np.mean(vs, axis=0)
        z[k] = complex(mv[0], mv[1])
        pool_tam[k] = len(pool)
        if len(pool) == 0:
            pool_vacio += 1
    mod_z = np.abs(z)
    ceros = []
    for i in range(1, n - 1):
        if mod_z[i] < mod_z[i - 1] and mod_z[i] <= mod_z[i + 1] \
                and mod_z[i] < umbral_cero:
            ceros.append((i + 1, float(mod_z[i])))
    s_sig = np.array(s_sig) if s_sig else np.zeros(0, dtype=complex)
    s_dom = np.array(s_dom) if s_dom else np.zeros(0, dtype=complex)
    rafaga = np.array(rafaga) if rafaga else np.zeros(0, dtype=int)
    r = cancelaciones / emitidos if emitidos else 0.0
    return dict(
        n=n, base=base, m=m, delta=delta, r_disp=r_disp, sigma=sigma,
        emitidos=emitidos, cancelaciones=cancelaciones,
        pool_final=len(pool), R=r,
        F_media=float(np.mean(f_sum) / n ** 3),
        pool_vacio=pool_vacio, pool_media=float(np.mean(pool_tam)),
        z_media=float(mod_z.mean()), z_min=float(mod_z.min()),
        n_ceros=len(ceros), ceros=ceros,
        s_final=complex(s_sig[-1]) if len(s_sig) else 0j,
        s_mod_final=float(abs(s_sig[-1])) if len(s_sig) else 0.0,
        s_mod_max=float(np.abs(s_sig).max()) if len(s_sig) else 0.0,
        # Detector corregido: la espiral domesticada no depende de M.
        s_dom_final=float(abs(s_dom[-1])) if len(s_dom) else 0.0,
        s_dom_mod_max=float(np.abs(s_dom).max()) if len(s_dom) else 0.0,
        rafaga_media=float(rafaga.mean()) if len(rafaga) else 0.0,
        rafaga_max=int(rafaga.max()) if len(rafaga) else 0,
        pasos_con_emision=len(rafaga),
        z=z, s_sig=s_sig, s_dom=s_dom,
    )


def correr_nulo_sesgado(n_emitidos, semilla=3, sigma=0.0):
    """Control fuera de la línea: ángulos sesgados en [-0.3, 0.3].
    La espiral se va caminando en vez de dar vueltas."""
    rng = np.random.default_rng(semilla)
    sx = sy = 0.0
    s_sig = []
    for i in range(1, n_emitidos + 1):
        th = rng.uniform(-0.3, 0.3)
        w = i ** (-sigma) if sigma > 0 else 1.0
        sx += w * math.cos(th)
        sy += w * math.sin(th)
        s_sig.append(complex(sx, sy))
    s_sig = np.array(s_sig)
    return dict(emitidos=n_emitidos,
                s_mod_final=float(abs(s_sig[-1])),
                s_mod_sobre_emit=float(abs(s_sig[-1]) / n_emitidos))


def veredicto_espiral(r):
    if r["emitidos"] == 0:
        return "SIN ESPIRAL: no hay emisiones, no hay ceros."
    if abs(r["R"] - 0.5) <= 0.02 and abs(r["F_media"] - 0.5) <= 0.02 \
            and r["n_ceros"] > 0 and r["s_mod_max"] < 10.0:
        return "EN LA LÍNEA: la espiral da vueltas y pasa por el origen."
    return "FUERA DE LA LÍNEA: la espiral se va caminando o no hay ceros."


def main():
    p = argparse.ArgumentParser(description="La espiral zeta del detector")
    p.add_argument("--angulo", type=float, default=0.4321)
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--r", type=float, default=0.35)
    p.add_argument("--m", type=int, default=8)
    p.add_argument("--delta", type=float, default=1e-8)
    p.add_argument("--sigma", type=float, default=0.5)
    a = p.parse_args()
    r = correr_espiral(n=a.n, base=a.angulo, m=a.m, delta=a.delta,
                       r_disp=a.r, sigma=a.sigma)
    print(f"Ángulo base: {r['base']}  n: {r['n']}  M: {r['m']}  "
          f"sigma: {r['sigma']}")
    print(f"R: {r['R']:.6f}  F: {r['F_media']:.6f}  "
          f"emitidos: {r['emitidos']}  pool vacío: "
          f"{r['pool_vacio']}/{r['n']} choques")
    print(f"Ceros de |z(k)| < 0.05: {r['n_ceros']}, primeros: "
          f"{[(k, round(v, 4)) for k, v in r['ceros'][:6]]}")
    print(f"Espiral S_sigma: |S| final {r['s_mod_final']:.4f}, "
          f"máx {r['s_mod_max']:.4f}")
    print(veredicto_espiral(r))


if __name__ == "__main__":
    main()
