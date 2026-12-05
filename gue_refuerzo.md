# Refuerzo del test GUE vs Poisson

Medido 2026-12-05. Código: `src/gue.py` (funciones nuevas al final
del archivo, las viejas intactas). Tests: `tests/test_gue.py`
(10/10, ~1m15s).

Datos: ensamble de 16 ángulos (`ANGULOS` en `src/gue.py`, semilla
`default_rng(12345)`), n=20,000 choques por ángulo, M=8,
delta=1e-8, r=0.35, sigma=0.5. Ceros = mínimos locales de |z(k)|
por debajo del umbral a. **5,922 ceros, 5,906 espaciados**
normalizados por ángulo (unfolding). Todo lo de este documento se
calcula sobre esos datos; los números finales se recalcularán con
el nuevo experimento GPU de haces independientes (otro agente lo
está rehaciendo). El entregable aquí es el método y el código.

## 1. KS reproducible

`ks_espaciamientos(s)` (scipy 1.11.4, `kstest` con las CDF
teóricas, sin parámetros estimados: la media es 1 por
construcción). Determinista: la misma entrada da siempre la
misma salida. La CDF de Wigner usada es la integral cerrada
F(s) = erf(2s/√π) − (4s/π)·exp(−4s²/π), verificada contra
integración numérica (diferencia < 1e-16 en s = 0.1, 0.5, 1, 2, 3).

| Hipótesis | D | p-valor |
|---|---|---|
| Poisson (exponencial) | **0.0344** | **1.7e-06** |
| GUE (Wigner) | **0.2701** | **≈ 0** |

Reproduce exactamente los valores publicados antes. El resto de
los estadísticos, sobre los mismos 5,906 espaciados: varianza
0.9957 (GUE 0.178, Poisson 1.000), fracción s<0.2 = 0.1653
(GUE 0.009, Poisson 0.1813), fracción s<0.5 = 0.3803 (GUE 0.118,
Poisson 0.393), fracción s>2 = 0.1256 (GUE 0.026, Poisson 0.135).

## 2. Intervalos de confianza de la tasa y el espaciado medio

320,000 choques en total (16 × 20,000).

| Cantidad | Medido | Error estándar | IC 95% | Teoría iid |
|---|---|---|---|---|
| Tasa de ceros /1000 | 18.51 | 0.24 | (18.03, 18.98) | 19.41 |
| Espaciado medio (choques) | 53.80 | 0.70 | (52.43, 55.17) | 51.51 |

La tasa es conteo casi Poisson (SE = √N/T); el espaciado medio
usa aproximación normal (N = 5,906). **El IC de la tasa excluye
el valor teórico iid 19.41 y el IC del espaciado excluye 51.51**:
el déficit del ~5% respecto a la predicción de muestras
independientes es real, no ruido. Es coherente con la
correlación débil del módulo, C_|z|(1) = +0.11, que suprime
ligeramente los mínimos locales. La predicción iid de Rayleigh
para la TASA sigue siendo buena (dentro del 6% en todos los
umbrales, ver §4); lo que se desvía un poco es la FORMA.

## 3. Bootstrap por bloques

`bootstrap_bloques(por_angulo, long_bloque=64, n_boot=1000,
semilla=12345)`: bloques circulares de espaciados consecutivos,
remuestreados dentro de cada ángulo (los bloques no cruzan de un
ángulo a otro) y concatenados. 1000 réplicas.

**Por qué bloques de 64 espaciados.** El tiempo de correlación
del fasor es ~1.5 choques y el espaciamiento medio ~53 choques:
dos espaciados consecutivos están ~53 choques aparte, así que no
comparten valores de |z| correlacionados (la autocorrelación del
módulo muere en 1-2 choques). Un bloque de 64 espaciados abarca
~64 × 53 = 3,400 choques, miles de tiempos de correlación: es
muy conservador. L=32 y L=128 dan los mismos IC (ver abajo).

| Estadístico | Medido | IC 95% bootstrap (L=64) | Poisson | GUE |
|---|---|---|---|---|
| D vs Poisson | 0.0344 | (0.0344, 0.0344) | 0 | 0.2701 |
| Fracción s<0.2 | 0.1653 | (0.1568, 0.1736) | 0.1813 | 0.009 |
| Varianza | 0.9957 | (0.9104, 1.0744) | 1.000 | 0.178 |

Estabilidad frente a L (500 réplicas, semilla 999):

| L | frac s<0.2 IC95 | var IC95 |
|---|---|---|
| 32 | (0.1558, 0.1747) | (0.9079, 1.0876) |
| 64 | (0.1568, 0.1736) | (0.9104, 1.0744) |
| 128 | (0.1573, 0.1732) | (0.9280, 1.0665) |

El resultado no depende de la longitud del bloque.

**Lectura honesta de los tres IC:**

- **Fracción s<0.2: el IC excluye el valor Poisson 0.1813.**
  El déficit de espaciados muy pequeños es real. Es la misma
  desviación que ve el KS (máxima en s ≈ 0.035).
- **Varianza: el IC contiene 1.000 (Poisson) y excluye 0.178
  (GUE) por un margen enorme.** La varianza por sí sola no
  distingue Poisson exacto de Poisson-like; GUE queda fuera.
- **D vs Poisson: el IC es casi degenerado, (0.0344, 0.0344),
  y eso hay que explicarlo, no esconderlo.** El bootstrap
  remuestrea DE los datos, así que la CDF remuestreada se queda
  pegada a la empírica y D se queda pegado al observado. Ese IC
  solo dice que la desviación no la mueven unos pocos puntos
  (D es estable bajo remuestreo). NO calibra la hipótesis nula.
  Para D la calibración correcta es el p-valor KS (1.7e-06) y
  la calibración paramétrica de abajo.

**Dos calibraciones honestas de D:**

- Ruido de remuestreo de la CDF: en cada réplica bootstrap se
  mide también D_vs_emp, la distancia KS entre la réplica y los
  datos originales (KS de dos muestras). Media 0.0103,
  percentil 95 = **0.0183**. D = 0.0344 es **1.9 veces** ese
  ruido: la desviación es ~2 veces lo que el remuestreo mueve
  la CDF.
- Calibración paramétrica bajo la nula Poisson
  (`calibracion_poisson`, 2000 muestras exponenciales de N=5906):
  percentil 95 nulo = **0.0175**, percentil 99 = 0.0218, p-valor
  empírico de D=0.0344 = **0.00000** (0 de 2000 réplicas llegan
  a 0.0344). El valor crítico clásico 1.36/√N = 0.0177 coincide.
  D observado es ~2 veces el valor crítico al 5%.

Conclusión del §3: el intervalo de D excluye 0 y excluye el
valor GUE (0.27) por un margen enorme, pero la exclusión de 0
la establece el p-valor KS y la calibración paramétrica, no el
IC bootstrap degenerado.

## 4. Sensibilidad al umbral

Los ceros se redefinen por umbral a partir de las MISMA z
guardadas (`ceros_desde_z`, misma regla de mínimo local que
`correr_espiral`); los espaciados se renormalizan por su media
en cada umbral. Mismos datos, misma dinámica, solo cambia la
definición del cero.

| a | ceros | tasa /1000 | espac. medio | D Poisson | p Poisson | D GUE | frac s<0.2 | var | tasa teór. |
|---|---|---|---|---|---|---|---|---|---|
| 0.02 | 1,006 | 3.14 | 312.73 | 0.0234 | 0.639 | 0.3011 | 0.1667 | 1.0359 | 3.18 |
| 0.03 | 2,239 | 7.00 | 142.05 | 0.0190 | 0.393 | 0.2789 | 0.1705 | 1.0154 | 7.12 |
| 0.05 | 5,922 | 18.51 | 53.80 | 0.0344 | 1.7e-06 | 0.2701 | 0.1653 | 0.9957 | 19.41 |
| 0.08 | 14,313 | 44.73 | 22.31 | 0.0831 | 2.2e-86 | 0.2647 | 0.1394 | 0.8791 | 47.46 |
| 0.10 | 21,523 | 67.26 | 14.84 | 0.1217 | 5.0e-278 | 0.2617 | 0.0956 | 0.8157 | 71.12 |

Tasa teórica iid: (1000/3)(1 − exp(−24a²)) con M=8. La tasa
medida es el 94–99% de la teórica en todo el rango: la
predicción de Rayleigh para la TASA funciona en todos los
umbrales.

**Veredicto por umbral:**

- **GUE rechazado en todo el rango**: D_gue entre 0.26 y 0.30
  en los cinco umbrales. El rechazo de GUE no depende del
  umbral.
- **Poisson exacto: depende del umbral.** En a = 0.02 y 0.03
  el KS NO lo rechaza (p = 0.64 y 0.39), pero ahí hay poca
  potencia (1,006 y 2,239 espaciados; el valor crítico al 5%
  es 0.043 y 0.029, mayor que D). En a = 0.05 lo rechaza con
  una desviación pequeña (D = 0.0344, déficit de espaciados
  muy pequeños). En a = 0.08 y 0.10 lo rechaza con una
  desviación mayor (D = 0.083 y 0.122, varianza 0.88 y 0.82,
  fracción s<0.2 cayendo a 0.14 y 0.096).
- **Por qué se desvía a umbrales altos:** con a = 0.10, |z|
  está por debajo del umbral ~7.7% del tiempo y los ceros son
  densos (uno cada ~15 choques). La serie |z| tiene memoria de
  1-2 choques, así que dos mínimos no pueden estar
  arbitrariamente cerca (hace falta una oscilación completa
  abajo-arriba) ni arbitrariamente lejos (los cruces son
  frecuentes): la distribución se estrecha respecto a la
  exponencial. A umbrales bajos los ceros son mínimos profundos
  y raros, bien separados, y el proceso se ve Poisson.
- **El veredicto vigente se mantiene en el umbral de trabajo
  (a = 0.05)**: cercanos a Poisson (tipo Poisson), NO
  exactamente Poisson, GUE rechazado. El matiz nuevo es que el
  rechazo de Poisson exacto es débil (D = 3.4% en la CDF) y
  crece con el umbral, mientras que el rechazo de GUE es
  fuerte y no depende del umbral.

## 5. Qué queda pendiente

- Recalcular todo con los datos del nuevo experimento GPU de
  haces independientes: las funciones de `src/gue.py` toman
  los espaciados (o las z) como entrada, así que el
  recálculo es correr el ensamble nuevo y repetir este
  documento. Los valores de aquí NO son los finales.
- El umbral de trabajo sigue siendo a = 0.05: es donde hay
  potencia estadística (5,906 espaciados) sin entrar en el
  régimen denso en que la definición del cero domina la forma.
