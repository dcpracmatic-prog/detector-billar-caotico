# Mediciones: qué mide cada variable y qué es redundante

Auditoría 2026-12-05. Método: para cada variable se decide con álgebra
y con números si es independiente o si es función determinista de otras
(o la misma cantidad con otro nombre). Los números citados son los
medidos: GPU (Tesla T4, 1,000 haces × 8 trayectorias × 200,000 choques, semilla 20261205,
3,642,807 ceros) salvo que se diga CPU.

Regla: una variable es **independiente** si no se puede calcular a partir
de las demás. Un resumen (media, máximo, fracción) de un objeto ya medido
no es independiente. Una cantidad que vale algo **por construcción**
(media 1.0000 tras normalizar por la propia media) no es una medida.

## 1. Autocorrelación del fasor (notebook, celda 8a)

| Variable | Definición | ¿Indep.? | Si no, de qué depende |
|---|---|---|---|
| C_z(τ) | ⟨z(k+τ) z*(k)⟩ / ⟨\|z\|²⟩, z = media de M velocidades | **sí** | Es el objeto; C_z(1) = −0.3333 es su valor en lag 1 |
| C_z(1) | primer lag | **sí** | Valor primario de C_z(τ) |
| primer lag con C_z < 1/e (= 1) | primer τ con C_z(τ) < 1/e | no | Funcional de C_z(τ): vale 1 porque C_z(1) = −0.33 < 0.368 |
| τ_int(z) = 1 + 2ΣC_z(τ) = 0.171 | integral estándar | no | Funcional de C_z(τ); dominado por C_z(1), los términos alternan y se cancelan |
| Σ\|C_z(0..50)\| = 1.991 | suma de módulos | no | Otro funcional de C_z(τ) |
| C_v(τ), C_v(1) = −0.3331, τ_int(v) = 0.171 | autocorrelación de UNA velocidad | no | **La misma cantidad medida en una trayectoria sola.** Álgebra: z = (1/M)Σv_j; si las trayectorias están descorrelacionadas, C_z(τ) = media_j C_v,j(τ). Medido CPU: C_z(1) vs C_v(1) difieren 0.003–0.008 (ruido de muestreo, SE ≈ 0.007 a n = 20,000); GPU: −0.3333 vs −0.3331. τ_int(z) vs τ_int(v): 0.171 vs 0.171 |
| C_z(1) por haz: media ± std | dispersión entre haces | no | Ruido del estimador, no una cantidad nueva (std 0.0020) |

## 2. Rayleigh de |z| (notebook 8b; espiral; superposición)

Un solo parámetro σ² = 1/(2M) = 1/16 (fijado por M = 8 y |v| = 1).
Todo lo demás es función de σ:

| Variable | Valor medido | ¿Indep.? | Álgebra |
|---|---|---|---|
| σ² = 1/(2M) | 1/16 | **sí** | El único parámetro |
| E\|z\|² = 2σ² = 1/M | 0.1251 (teoría 0.125) | no | = 2σ² |
| E\|z\| = σ√(π/2) | 0.3159 (teoría 0.3133) | no | = σ√(π/2); σ sacado de E\|z\|² (0.2512) predice 0.3148 |
| P(\|z\| < 0.05) = 1 − exp(−a²/2σ²) | 0.0188 (teoría 0.0198) | no | = 1 − exp(−0.05²/2σ²); con el mismo σ predice 0.0196 |
| z_media (espiral) | 0.3168 | no | Es E\|z\| en otro módulo |
| coh_media = E\|C\|, coh_rms = √E\|C\|² | 0.3170 / 0.3544 | no | \|C\| es Rayleigh con el mismo σ: media σ√(π/2) = 0.3133, RMS 1/√M = 0.3536. coh_azar_rms = 1/√M es la teoría, no una medida |
| z_min | < 0.01 | no | Extremo de n muestras Rayleigh; lo fijan σ y n. No entra en ningún veredicto |
| coh_inicial ≈ 1 | 1.0 | no | Condición inicial por construcción (las M velocidades empiezan casi iguales). Chequeo de cordura, no medida |
| coh_100, coh_final_media | — | no | Más resúmenes de la misma distribución estacionaria de \|C\| |

## 3. Ceros y espaciados (notebook 8c, 8e, 8f; gue.py)

| Variable | Valor medido | ¿Indep.? | Álgebra |
|---|---|---|---|
| Tasa de ceros | 18.21 / 1000 choques | **sí** | Una cantidad; predicha 19.41 por Rayleigh iid, ratio 0.938 |
| Espaciado medio | 54.88 choques | no | **Recíproco de la tasa:** 1000/18.21 = 54.91 (la diferencia es efecto de borde O(1/N)) |
| Mediana del espaciado | 38.0 | no | Para una exponencial, mediana = media·ln2 = 38.0; coincide con lo medido |
| Ceros totales | 3,642,807 | no | Tasa × (haces × choques) |
| Ceros por haz (media 3643, mín 3478, máx 3836) | — | no | La tasa por haz; su dispersión es ruido Poisson entre haces |
| n_ceros (espiral, 375 a n = 20,000) | 375 | no | La misma tasa a otra n (375/20,000·1000 = 18.75) |
| ceros_por_1000 (barrido) | — | no | n_ceros/n·1000, la misma tasa reescalada |
| KS D vs Poisson | 0.0358 (CPU 0.0344, p = 1.7e-06) | **sí** | El resumen de la desviación de forma de la CDF de espaciados |
| KS D vs GUE | 0.3108 (CPU 0.2701) | no | Funcional de la **misma** CDF empírica comparada con otra curva; su valor grande es consecuencia de que la CDF está cerca de Poisson y lejos de GUE |
| Fracción s < 0.2 | 0.1577 (Poisson 0.1813) | no | F_emp(0.2), **un punto de la misma CDF** cuya desviación máxima es D (en s ≈ 0.035). En GPU, F_emp − F_pois = −0.0236 en s = 0.2. En el ensamble CPU: F_emp − F_pois = −0.0160 en s = 0.2, −0.0132 en s = 0.5, +0.0097 en s = 2.0: todos puntos de la misma curva de desviación |
| Varianza de s | 0.9957 (Poisson 1.000) | no | Otro funcional de la misma distribución (momento segundo) |
| χ² vs Poisson | 30.9 (12 g.l., p = 0.002) | no | Otro funcional de la misma desviación |
| Media de s normalizados | 1.0000 | no | **Vacuo: es 1 por construcción** (cada ángulo se normaliza por su propia media). Igual para las medias de Δk, Δz, Δphi, Δr, Δθ en Pitágoras: todas 1.0000 por construcción, no son medidas |
| C_\|z\|(1) | 0.1055 | **sí** | La correlación del módulo; es lo que explica la corrección de la tasa (0.938) y la desviación KS |
| τ_int(\|z\|) | 1.376 | no | Funcional de C_\|z\|(τ), dominado por C_\|z\|(1): 1 + 2(0.1055 + 0.019 + …) = 1.376 |
| Tasa teórica iid 19.41 / espaciado 51.51 | — | no | Predicción, no medida: (1/3)(1 − exp(−3a²/2σ²)) con el σ de §2 |

## 4. Decoherencia (notebook 8d; superposición)

| Variable | Valor medido | ¿Indep.? | Álgebra |
|---|---|---|---|
| k_decoherencia (distribución: mediana 22, media 26.6, Q25 20, Q75 25) | mediana 22 | **sí** | Una distribución; su escala la fija ln(1/δ)/λ |
| ln(1/δ)/λ = 24.6 | teoría | no | Predicción de la escala, no una medida. El cociente medido/teoría es 0.89 a δ = 1e-8 pero 0.32 a δ = 1e-2 (medido 2 vs 6.2): la teoría ignora la desincronización de la secuencia de choques. Es un chequeo de escala, no una constante independiente |
| Fracción k_dec ≤ 30 = 0.921 | — | no | Resumen de la misma distribución |
| Media / mediana / cuartiles de k_dec | — | no | Resúmenes de la misma distribución |

## 5. Detector: F y R (sinai.py, superposicion.py, detector.py)

| Variable | Valor medido | ¿Indep.? | Álgebra |
|---|---|---|---|
| F (pesos de Galperin) | → 0.5 | **sí** | Equipartición de energía: ⟨vx²⟩ → 1/2 |
| media_ex | → 0.5 | no | **El mismo ⟨vx²⟩ con pesos uniformes.** Difiere de F en 2.4e-07 a n = 20,000 (los pesos de Galperin varían solo O(1/n) en relativo). Estimador redundante del mismo quantity; se conserva por compatibilidad, no se usa en ningún veredicto |
| R = cancelaciones / emitidos | 0.499909 | **sí, con matiz** | Es la identidad del pool (R = 1/2 − pool/(2·emitidos), auditoría 2026-12-05). El contenido independiente es que el pool se quede acotado (pool_media ~2, pool_max ~11), no el 0.5 en sí: el modelo nulo con vectores aleatorios da el mismo R |
| R_identidad | = R | no | **Era R calculada dos veces con otro nombre. UNIFICADA 2026-12-05:** eliminada de `correr_superposicion`; `detector.py` la calcula en línea desde los conteos; el test verifica la identidad desde los conteos |
| emitidos | 10,982 (M = 8) | no | ≈ choques_dispersor/π. Medido (M = 1): 4,413/π = 1404.7 vs 1404; 4,227/π = 1345.5 vs 1345. El error es < 1 por trayectoria (el residuo) |
| cancelaciones | 5,490 | no | (emitidos − pool_final)/2, por la identidad del pool |
| choques_dispersor | ~22% (4,413/20,000) | **sí** | Tasa de choques con el dispersor: geometría + ergodicidad |
| pool_final | 2 | no | Entra en la identidad de R (R = 1/2 − pool/(2·emitidos)) |
| pool_media, pool_max | ~2 / ~11 | no | Resúmenes del mismo proceso de tamaño del pool |
| cruces de costura | 4,144 (n = 50,000) | **sí** | Descriptivo: cuánto gira la trayectoria. No entra en ningún veredicto |
| lado_interno | 0.491 | no | ≈ 1/2 por simetría del conteo por vueltas (fluctuación ~1/√cruces ≈ 0.016) |
| F vs R | corr 0.062 en el barrido | **independientes entre sí** | Medidas en 50 filas caóticas de barrido.csv: corr(F − 0.5, R − 0.5) = 0.062; F tiene std 0.0042 y R std 0.000206 (F converge como 1/√n, R como pool/emitidos ~ 1/n). Falla uno sin que falle el otro: en π/4, F = 0.5 exacto con R = 0; en el modelo nulo, R = 0.5 sin F. No miden lo mismo |

## 6. Espiral (espiral.py)

| Variable | ¿Indep.? | Álgebra |
|---|---|---|
| s_mod_max, s_mod_final | no | Dos resúmenes de la misma trayectoria S_σ(k) (máximo y valor final) |
| s_dom_mod_max, s_dom_final | no | Lo mismo para la espiral domesticada (el detector corregido) |
| rafaga_media | no (derivado) | Emisiones medias por paso con emisión; sigue de M y de la tasa de emisión. Su valor > 1 es el diagnóstico de la ráfaga |
| pool_vacio (3,079/20,000) | no | Fracción de pasos con pool vacío; otro resumen del mismo proceso de pool (el "cero exacto del canal") |
| z_media, z_min | no | Ver §2 (E\|z\| y extremo Rayleigh) |
| n_ceros, ceros | no | Ver §3 (la misma tasa) |

## 7. GUE (gue.py)

Varianza, fracciones s < 0.2 / s < 0.5 / s > 2, histograma, KS D y χ²
son **funcionales de una sola CDF empírica** (la de los espaciados
normalizados). Ver §3. El contenido independiente es esa CDF (una
función) más su media (la tasa).

## 8. Pitágoras 2D y 3D (pitagoras.py, pitagoras3d.py)

| Variable | ¿Indep.? | Álgebra |
|---|---|---|
| Distribución conjunta (Δk, Δz) | **sí** | Información nueva respecto a la marginal de Δk: dos espaciados pueden ser exponenciales y estar correlacionados. El test es la conjunta, no sus marginales |
| r(Δk, Δz) = 0.0105, ρ, D, medias condicionales | no | Funcionales de la misma conjunta; lo que decide es D vs remezclado (−0.31σ) |
| Δphi | no | La misma pareja de fasores vista solo en fase: Δz² = \|z_{i+1}\|² + \|z_i\|² − 2\|z_{i+1}\|\|z_i\|cos Δphi |
| D (hipotenusa), media 1.5598 | no | Funcional de las dos marginales; su valor absoluto no decide nada, lo que decide es D vs remezclado |
| Δr, Δθ (3D) | no (datos nuevos no) | Descomposición polar de la misma diferencia Δz. El 3D es la misma prueba con una lente más fina (detecta memoria radial o angular por separado), no un conjunto de datos nuevo |
| D3 media 2.0071, CV 0.4621 | no | Funcionales de las tres marginales; lo que decide es CV vs remezclado (+0.24σ) |
| Correlaciones 3D (0.0064, 0.0100, −0.0014) | no | Funcionales de la misma conjunta |

## 9. Nicómaco (nicomaco.py)

| Variable | ¿Indep.? | Álgebra |
|---|---|---|
| \|Z_Nic\| | no en caos | ≈ \|media simple\| (difieren O(1/n)); otra sonda de la misma uniformidad de fases que da la Rayleigh de §2. **Su contenido independiente es la ley exacta en π/4: \|Z_Nic\| = √2/n²** (huella del ciclo de 4 fases; pendiente log-log −2) |
| \|S_0.5\| | **sí** | La espiral: no colapsa, se queda en 3–6. Es otra cantidad (suma con pesos j^(−1/2)) |
| \|S_Nic,0.5\| | no | Coincide con \|Z_Nic\| (< 1e-3 en todos los casos) |
| pendiente log-log | no | Ajuste a los valores de \|Z_Nic\| (derivado) |

## 10. Barrido (barrido.py, barrido.csv)

ceros_por_1000 es n_ceros reescalado; z_media es E\|z\| (§2); R, F,
n_ceros y s_mod_max ya están clasificados arriba.

## Conjunto mínimo independiente

Lo que queda cuando se quita todo lo redundante (12 cantidades):

1. λ ≈ 0.7475 / choque (Lyapunov; fija la escala de decoherencia).
2. C_z(1) = −0.33 (memoria del fasor a un choque; la función C_z(τ)
   entera es un solo objeto).
3. σ_Rayleigh de \|z\| (E\|z\|² = 1/M; fija E\|z\|, P(\|z\| < a), z_media,
   coh_media y coh_rms).
4. C_\|z\|(1) = +0.1055 (memoria del módulo; explica la corrección de
   la tasa y la desviación KS).
5. Tasa de ceros 18.21/1000 (o espaciado medio 54.88: son recíprocos;
   su ratio 0.938 con la predicción iid es la corrección de (4)).
6. KS D vs Poisson 0.0358 (desviación de forma de la CDF de
   espaciados; fracciones, varianza y χ² son la misma desviación
   reexpresada).
7. Distribución de k_decoherencia (mediana 22; escala ln(1/δ)/λ).
8. F → 0.5 (equipartición de energía).
9. R → 0.5 vía pool acotado (pool_media ~2, pool_max ~11). Matiz de
   auditoría: R es la identidad del mecanismo, no una ley del billar.
10. Tasa de choques con el dispersor ~22%.
11. Veredicto de Pitágoras: los pares de ceros consecutivos son
    independientes (la conjunta, no la marginal). El 3D añade la
    descomposición radial/angular de la misma prueba.
12. \|S_0.5\| ~ 3–6 (la espiral no colapsa); y la ley exacta
    \|Z_Nic\| = √2/n² en π/4.

Todo lo demás que se publica es una de estas doce cantidades vista
con otro nombre, reescalada, resumida o comparada con otra curva.

## Cambios de código de esta auditoría

- `R_identidad` eliminada de `correr_superposicion` (era R con otro
  nombre). `detector.py` calcula la identidad en línea desde los
  conteos; `tests/test_detector.py` la verifica desde los conteos.
- `paso` (sinai.py) corregido en 4 puntos (ver `tests/test_simulador.py`):
  ángulo 0 (división por cero → −inf/nan), esquina exacta (solo se
  invertía una componente y se tragaba un paso de tiempo cero),
  r = 0 (choque fantasma con un dispersor-punto) y reflexión
  inmediata al invertir (la guarda 1e-9 bloqueaba el re-choque en
  t ≈ 0 y la reversibilidad fallaba en O(1)). Ninguno de estos casos
  ocurre en una corrida hacia adelante: los valores publicados
  (emitidos 1404, cancelaciones 702, R = 0.5, 375 ceros,
  pool_vacio 3079, k_dec 21) son idénticos antes y después.
