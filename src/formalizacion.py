"""Formalización del detector: regularidad, caos y mezcla contra referencias conocidas.

El detector (src/detector.py) decide con umbrales propios:
  REGULAR si no hay choques con el dispersor (emitidos = 0);
  CAÓTICO Y MEZCLADO si |R - 0.5| <= 0.02 y |F - 0.5| <= 0.02;
  CAÓTICO, SIN MEZCLAR TODAVÍA en otro caso.
Este módulo NO cambia esos umbrales ni esa lógica. Lo que hace es
definir matemáticamente qué significan regularidad, caos y mezcla,
medir cada definición con una referencia conocida independiente
(no con los umbrales del detector), y comparar los dos veredictos.

Referencias usadas (todas verificables, ninguna inventada):
- Sinaí (1970): el billar dispersivo es K-mezclante (luego mezclante
  y ergódico) para casi toda condición inicial. Garantiza mezcla en
  el límite, no dice a qué velocidad ni para una trayectoria finita.
- Young (1998), Ann. of Math. 147, 585-650: decaimiento exponencial
  de correlaciones para una clase de billares dispersivos (horizonte
  finito). Nuestra caja tiene horizonte infinito (corredores paralelos
  a las paredes que nunca tocan el disco), así que el resultado fino
  para nosotros es el de Dahlqvist: en tiempo continuo la
  autocorrelación de la velocidad decae como C(t) ~ c(R)/t.
- Dahlqvist (1996), arXiv:chao-dyn/9601007: en el límite R -> 0, el
  exponente de Lyapunov del mapa de disco a disco es
  lambda_mapa = -2 log(R') + C, C = 1 - 4 log 2 + 27*zeta(3)/(2 pi^2),
  con R' el radio en unidades del lado de la caja. Es una fórmula
  asintótica (R' -> 0), no un valor tabulado para R = 0.35: se usa
  como comparación aproximada, no como verdad exacta. No existe un
  valor de literatura tabulado para lambda por choque con R = 0.35
  en caja de lado 2; decir lo contrario sería inventarlo.
- Birkhoff: ergodicidad significa promedio temporal = promedio
  espacial. Para el ángulo de la velocidad, uniforme en [0, 2pi),
  E[cos^2] = 1/2 exacto. Esa es la referencia de F -> 1/2.
- Geometría (cuerda media): la fracción de choques con el dispersor
  es P_disco / P_total = 2 pi r / (8 + 2 pi r). Es una predicción
  exacta de la medida invariante, no un ajuste.

Hallazgos que esta formalización deja por escrito (medidos aquí):
- F = 0.5 NO distingue regular de caótico: la órbita regular de
  pi/4 da E[cos^2] = 0.5 exacto (sus 4 ángulos tienen cos^2 = 1/2).
  Lo que distingue es la uniformidad del ángulo (KS) y que haya
  choques con el dispersor. El detector ya lo maneja así (regular
  = emitidos 0), pero F por sí solo no es un test de caos.
- La correlación en índice de choque decae en 1 choque, pero en
  tiempo continuo hay cola ~1/t (Dahlqvist): "mezcla" en índice
  de choque no es lo mismo que mezcla en tiempo continuo.
- El piso de ruido del método de Benettin aquí es lambda ~ 0.002
  (medido en pi/4): un lambda < 0.05 se lee como cero.
"""
import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sinai import paso
from superposicion import correr_superposicion
from detector import veredicto

# Umbrales operativos de la REFERENCIA (no del detector). Están
# calibrados con el piso de ruido medido, no con los umbrales 0.02
# del detector: lambda_regular = 0.05 es 25x el lambda medido en
# pi/4 (0.0018) y 15x menor que el lambda caótico (~0.75).
LAMBDA_REGULAR = 0.05
KS_P_MEZCLA = 0.01
E_COS2_TOL = 0.02
TASA_TOL = 0.02
LAG_CORRELACION_MAX = 5


# ---------------------------------------------------------------- geometría
def zeta3(n=200000):
    """zeta(3) = suma 1/k^3, por suma directa (error ~1e-11)."""
    k = np.arange(1, n + 1, dtype=float)
    return float(np.sum(1.0 / k ** 3))


def area_libre(r_disp):
    """Área de la caja [-1,1]^2 menos el disco: 4 - pi r^2."""
    return 4.0 - math.pi * r_disp ** 2


def tasa_dispersor_geometrica(r_disp):
    """Fracción de choques con el dispersor predicha por la medida
    invariante: P_disco / P_total = 2 pi r / (8 + 2 pi r)."""
    return 2.0 * math.pi * r_disp / (8.0 + 2.0 * math.pi * r_disp)


def camino_libre_dispersor(r_disp):
    """Tiempo medio entre choques con el dispersor (|v| = 1):
    A_libre / (2 r)."""
    return area_libre(r_disp) / (2.0 * r_disp)


def cuerda_media(r_disp):
    """Tiempo medio entre choques cualesquiera: pi * A_libre / P_total."""
    return math.pi * area_libre(r_disp) / (8.0 + 2.0 * math.pi * r_disp)


def lambda_dahlqvist(r_disp):
    """lambda del mapa de disco a disco según Dahlqvist (1996),
    fórmula asintótica R' -> 0: lambda = -2 log(R') + C con
    C = 1 - 4 log 2 + 27 zeta(3) / (2 pi^2) y R' = r / 2 (el radio
    en unidades del lado de la caja; Dahlqvist usa cuadrado unidad).
    Devuelve dict con R', C y lambda_mapa. NO es lambda por choque:
    para comparar hay que dividir el lambda por choque entre la tasa
    de choques con el dispersor (ver comparar_lambda_dahlqvist)."""
    r_prima = r_disp / 2.0
    c = 1.0 - 4.0 * math.log(2.0) + 27.0 * zeta3() / (2.0 * math.pi ** 2)
    return dict(r_prima=r_prima, C=c,
                lambda_mapa=-2.0 * math.log(r_prima) + c)


# ---------------------------------------------------------------- Lyapunov
def lyapunov_benettin(angulo, n=5000, delta0=1e-8, r_disp=0.35,
                      inicio=(-0.7, 0.2)):
    """Exponente de Lyapunov máximo por choque, método de Benettin:
    dos trayectorias separadas delta0, renormalización a delta0 en
    cada choque, lambda = media de log(dk / d0). Adaptado del código
    existente (proyecto funcional-discreto-colisiones, lyapunov_benettin.py),
    usando el mismo paso que el simulador (sinai.paso). Devuelve
    (lambda, error_estándar). Piso de ruido medido: 0.0018 en pi/4."""
    p1 = np.array(inicio, dtype=float)
    v1 = np.array([math.cos(angulo), math.sin(angulo)], dtype=float)
    p2 = p1.copy()
    v2 = np.array([math.cos(angulo + delta0), math.sin(angulo + delta0)],
                  dtype=float)
    d0 = np.linalg.norm(np.concatenate([p2 - p1, v2 - v1]))
    tasas = []
    for _ in range(n):
        p1, v1, _ = paso(p1, v1, r_disp)
        p2, v2, _ = paso(p2, v2, r_disp)
        diff = np.concatenate([p2 - p1, v2 - v1])
        dk = np.linalg.norm(diff)
        tasas.append(math.log(dk / d0))
        renorm = diff * (d0 / dk)
        p2 = p1 + renorm[:2]
        v2 = v1 + renorm[2:]
        v2 = v2 / np.linalg.norm(v2)
    tasas = np.array(tasas)
    return float(tasas.mean()), float(tasas.std() / math.sqrt(n))


def pendiente_separacion(angulo, n=200, delta0=1e-8, r_disp=0.35,
                         inicio=(-0.7, 0.2), hasta=26):
    """Pendiente del crecimiento logarítmico de la separación entre
    dos trayectorias vecinas, antes de saturar (k = 1..hasta).
    Es la medida directa de divergencia, sin renormalizar: debe
    coincidir con el lambda de Benettin dentro del error del ajuste.
    Devuelve dict con pendiente, R^2 del ajuste y log-separación final."""
    p1 = np.array(inicio, dtype=float)
    v1 = np.array([math.cos(angulo), math.sin(angulo)], dtype=float)
    p2 = p1.copy()
    v2 = np.array([math.cos(angulo + delta0), math.sin(angulo + delta0)],
                  dtype=float)
    d0 = np.linalg.norm(np.concatenate([p2 - p1, v2 - v1]))
    logs = []
    for _ in range(n):
        p1, v1, _ = paso(p1, v1, r_disp)
        p2, v2, _ = paso(p2, v2, r_disp)
        dk = np.linalg.norm(np.concatenate([p2 - p1, v2 - v1]))
        logs.append(math.log(dk / d0))
    logs = np.array(logs)
    ks = np.arange(1, hasta + 1, dtype=float)
    ys = logs[:hasta]
    a, b = np.polyfit(ks, ys, 1)
    pred = a * ks + b
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    return dict(pendiente=float(a), r2=1.0 - ss_res / ss_tot if ss_tot else 0.0,
                log_sep_final=float(logs[-1]), n=n)


# ---------------------------------------------------------------- trayectoria
def trayectoria_angulos(angulo, n=20000, r_disp=0.35, inicio=(-0.7, 0.2)):
    """Corre una trayectoria y guarda, por choque: el ángulo de la
    velocidad phi, vx^2 y si fue choque con el dispersor."""
    pos = np.array(inicio, dtype=float)
    vel = np.array([math.cos(angulo), math.sin(angulo)], dtype=float)
    phis = np.zeros(n)
    ex = np.zeros(n)
    es_disp = np.zeros(n, dtype=bool)
    for k in range(n):
        pos, vel, disp = paso(pos, vel, r_disp)
        phis[k] = math.atan2(vel[1], vel[0])
        ex[k] = vel[0] ** 2
        es_disp[k] = disp
    return dict(phis=phis, ex=ex, es_disp=es_disp,
                tasa_dispersor=float(es_disp.mean()),
                e_cos2=float(ex.mean()))


# ---------------------------------------------------------------- KS
def p_valor_ks(d, n):
    """p-valor asintótico (dos lados) del test KS, serie de Kolmogorov:
    lam = (sqrt(n) + 0.12 + 0.11/sqrt(n)) * D;
    p = 2 * suma_k (-1)^(k-1) exp(-2 k^2 lam^2).
    Implementación propia (numpy), sin scipy, para que el módulo no
    dependa de nada más que numpy. Verificado contra scipy."""
    if d <= 0:
        return 1.0
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
    if lam < 0.01:
        return 1.0
    total = 0.0
    for k in range(1, 101):
        term = math.exp(-2.0 * k * k * lam * lam)
        if term < 1e-16 and k > 2:
            break
        total += (-1.0) ** (k - 1) * term
    return float(min(1.0, max(0.0, 2.0 * total)))


def ks_uniforme(muestra):
    """Estadístico D de Kolmogorov-Smirnov de la muestra de ángulos
    contra la uniforme en [0, 2 pi), y su p-valor. La muestra son
    ángulos en radianes (se reducen módulo 2 pi). Advertencia honesta:
    el p-valor supone muestras independientes; los ángulos de choques
    consecutivos están débilmente anticorrelacionados (C(1) ~ -0.33),
    así que el p real es algo mayor que el reportado. Devuelve (D, p)."""
    x = np.sort(np.asarray(muestra, dtype=float) % (2.0 * math.pi))
    x = x / (2.0 * math.pi)
    n = len(x)
    ecdf = np.arange(1, n + 1) / n
    d_mas = float(np.max(ecdf - x))
    d_menos = float(np.max(x - np.arange(0, n) / n))
    d = max(d_mas, d_menos)
    return d, p_valor_ks(d, n)


# ---------------------------------------------------------------- correlación
def autocorrelacion(x, maxlag=50):
    """Autocorrelación normalizada C(tau), tau = 0..maxlag."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    den = float((x * x).mean())
    out = [1.0]
    for t in range(1, maxlag + 1):
        out.append(float((x[t:] * x[:-t]).mean() / den))
    return np.array(out)


def tiempo_correlacion(c):
    """De una autocorrelación c (c[0] = 1): primer lag con C < 1/e,
    y tau_int = 1 + 2 * suma C(1..)."""
    debajo = np.where(np.asarray(c)[1:] < 1.0 / math.e)[0]
    primer = int(debajo[0]) + 1 if len(debajo) else None
    tau_int = 1.0 + 2.0 * float(np.sum(np.asarray(c)[1:]))
    return dict(primer_lag_bajo_1e=primer, tau_int=tau_int)


# ---------------------------------------------------------------- referencias
def medir_referencias(angulo, n=20000, r_disp=0.35, n_benettin=5000):
    """Mide todas las cantidades de referencia para un ángulo:
    lambda de Benettin, pendiente de separación, tasa de dispersor
    contra la geométrica, uniformidad KS del ángulo, E[cos^2] contra
    1/2, y decaimiento de la autocorrelación de vx. Devuelve un dict."""
    lam, lam_err = lyapunov_benettin(angulo, n=n_benettin, r_disp=r_disp)
    sep = pendiente_separacion(angulo, r_disp=r_disp)
    tr = trayectoria_angulos(angulo, n=n, r_disp=r_disp)
    d_ks, p_ks = ks_uniforme(tr["phis"])
    vx = np.sqrt(tr["ex"]) * np.sign(np.cos(tr["phis"]))
    c_vx = autocorrelacion(vx, maxlag=50)
    tc = tiempo_correlacion(c_vx)
    return dict(
        angulo=angulo, n=n, r_disp=r_disp,
        lambda_benettin=lam, lambda_error=lam_err,
        pendiente_separacion=sep["pendiente"],
        separacion_r2=sep["r2"],
        choques_dispersor=int(tr["es_disp"].sum()),
        tasa_dispersor=tr["tasa_dispersor"],
        tasa_geometrica=tasa_dispersor_geometrica(r_disp),
        ks_d=d_ks, ks_p=p_ks,
        e_cos2=tr["e_cos2"],
        c_vx1=float(c_vx[1]),
        primer_lag_bajo_1e=tc["primer_lag_bajo_1e"],
        tau_int_vx=tc["tau_int"],
    )


def veredicto_referencia(med):
    """Veredicto desde las referencias (no desde los umbrales del
    detector). Categorías: REGULAR / CAÓTICO Y MEZCLADO /
    CAÓTICO, SIN MEZCLAR TODAVÍA. Criterios (operativos, documentados
    en docs/formalization.md, §1.3):
    - REGULAR si no hay choques con el dispersor o lambda < 0.05.
    - CAÓTICO Y MEZCLADO si lambda >= 0.05 y el ángulo es uniforme
      (KS p >= 0.01), E[cos^2] está a 0.02 de 1/2, la correlación
      decae (primer lag < 1/e en 5 choques o menos) y la tasa de
      dispersor está a 0.02 de la geométrica.
    - Si no, CAÓTICO, SIN MEZCLAR TODAVÍA."""
    if med["choques_dispersor"] == 0 or med["lambda_benettin"] < LAMBDA_REGULAR:
        return "REGULAR"
    if (med["ks_p"] >= KS_P_MEZCLA
            and abs(med["e_cos2"] - 0.5) <= E_COS2_TOL
            and med["primer_lag_bajo_1e"] is not None
            and med["primer_lag_bajo_1e"] <= LAG_CORRELACION_MAX
            and abs(med["tasa_dispersor"] - med["tasa_geometrica"]) <= TASA_TOL):
        return "CAÓTICO Y MEZCLADO"
    return "CAÓTICO, SIN MEZCLAR TODAVÍA"


def comparar_lambda_dahlqvist(r_disp, lam_benettin, tasa):
    """Compara el lambda medido (por choque) con la fórmula asintótica
    de Dahlqvist (mapa de disco a disco). Conversión: lambda_mapa =
    lambda_por_choque / tasa (choques por retorno al disco).
    'tasa' debe ser la tasa geométrica (estable) o la medida.
    Devuelve el valor medido, el asintótico y la diferencia relativa,
    con la advertencia de que la fórmula es R' -> 0 y aquí R' = r/2
    no es pequeño."""
    dah = lambda_dahlqvist(r_disp)
    lam_mapa = lam_benettin / tasa
    return dict(r_disp=r_disp,
                lambda_mapa_medido=float(lam_mapa),
                lambda_mapa_dahlqvist=dah["lambda_mapa"],
                diferencia_relativa=float(
                    (lam_mapa - dah["lambda_mapa"]) / dah["lambda_mapa"]),
                advertencia="fórmula asintótica R'->0; R' = %.3f no es pequeño"
                            % dah["r_prima"])


CASOS = [
    ("pi/4 (regular)", math.pi / 4),
    ("0.4321 (caótico)", 0.4321),
    ("1.5598 (lento)", 1.559773826730817),
]


def comparar_casos(casos=None, n=20000, r_disp=0.35, m=8, delta=1e-8):
    """Para cada caso, veredicto del detector (superposición M=8,
    delta=1e-8, sin tocar su lógica) frente al veredicto de las
    referencias (medir_referencias + veredicto_referencia).
    Devuelve una lista de dicts con ambos veredictos y un flag
    'coincide'. No cambia ningún umbral del detector: si discrepan,
    la discrepancia queda registrada como hallazgo."""
    if casos is None:
        casos = CASOS
    out = []
    for nombre, angulo in casos:
        s = correr_superposicion(n=n, base=angulo, m=m, delta=delta,
                                 r_disp=r_disp)
        det = veredicto(s)
        if "REGULAR" in det:
            det_cat = "REGULAR"
        elif "MEZCLADO" in det:
            det_cat = "CAÓTICO Y MEZCLADO"
        else:
            det_cat = "CAÓTICO, SIN MEZCLAR TODAVÍA"
        med = medir_referencias(angulo, n=n, r_disp=r_disp)
        ref_cat = veredicto_referencia(med)
        out.append(dict(
            nombre=nombre, angulo=angulo, n=n, r_disp=r_disp,
            detector=det_cat, referencia=ref_cat,
            coincide=(det_cat == ref_cat),
            F_media=s["F_media"], R=s["R"], emitidos=s["emitidos"],
            lambda_benettin=med["lambda_benettin"],
            ks_d=med["ks_d"], ks_p=med["ks_p"],
            e_cos2=med["e_cos2"],
            tasa_dispersor=med["tasa_dispersor"],
            tasa_geometrica=med["tasa_geometrica"],
            c_vx1=med["c_vx1"],
            primer_lag_bajo_1e=med["primer_lag_bajo_1e"],
        ))
    return out


if __name__ == "__main__":
    for caso in comparar_casos():
        print(f"{caso['nombre']}: detector={caso['detector']}  "
              f"referencia={caso['referencia']}  coincide={caso['coincide']}")
        print(f"  lambda={caso['lambda_benettin']:.4f}  KS D={caso['ks_d']:.4f} "
              f"p={caso['ks_p']:.3g}  E[cos^2]={caso['e_cos2']:.4f}  "
              f"tasa={caso['tasa_dispersor']:.4f} (geom {caso['tasa_geometrica']:.4f})  "
              f"C_vx(1)={caso['c_vx1']:.3f}  F={caso['F_media']:.4f} R={caso['R']:.4f}")
    d = comparar_lambda_dahlqvist(0.35, 0.7475,
                                  tasa_dispersor_geometrica(0.35))
    print("Dahlqvist r=0.35: lambda_mapa medido=%.3f asintótico=%.3f "
          "dif=%.1f%%" % (d["lambda_mapa_medido"],
                          d["lambda_mapa_dahlqvist"],
                          100 * d["diferencia_relativa"]))
