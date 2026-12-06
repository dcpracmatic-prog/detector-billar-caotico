# Formalización del detector: regularidad, caos y mezcla

**Fecha:** 2026-12-05. **Código:** `src/formalizacion.py`. **Tests:**
`tests/test_formalizacion.py` (14/14). Este documento define
matemáticamente qué significan regularidad, caos y mezcla, mide cada
definición contra una referencia conocida independiente (no contra los
umbrales propios del detector), y compara los dos veredictos.
No cambia ningún umbral ni ninguna regla de `src/detector.py`.

El detector decide así (umbrales propios, sin tocar):
- **REGULAR:** 0 choques con el dispersor (emitidos = 0).
- **CAÓTICO Y MEZCLADO:** hay choques, |R − 0.5| ≤ 0.02 y |F − 0.5| ≤ 0.02.
- **CAÓTICO, SIN MEZCLAR TODAVÍA:** hay choques pero F o R lejos de 0.5.

## 1. Definiciones matemáticas

### 1.1 Regularidad

**Definición.** Una trayectoria es regular si su exponente de Lyapunov
máximo es cero y su movimiento es periódico o cuasi-periódico: dos
condiciones iniciales vecinas se mantienen vecinas (separación acotada,
sin crecimiento exponencial).

$$\lambda = \lim_{n \to \infty} \frac{1}{n} \log \frac{d_n}{d_0} = 0$$

**Criterio operativo.** λ de Benettin (dos trayectorias separadas
δ₀ = 10⁻⁸, renormalización a δ₀ en cada choque, n = 5000) menor que
0.05. El umbral 0.05 es 25× el piso de ruido del método, medido en
π/4 (λ = 0.0018 ± 0.0002), y 15× menor que el λ caótico (~0.75).

**Control.** El ángulo π/4 es una órbita periódica exacta: la partícula
cicla 4 direcciones (45°, 135°, 225°, 315°), nunca toca el dispersor
(0 choques en n = 100 000), λ = 0.0018 ≈ 0.

### 1.2 Caos

**Definición.** Hay caos si λ > 0: dos trayectorias vecinas divergen
exponencialmente, dₙ ≈ d₀·e^{λn}, hasta saturar en el tamaño de la caja.

**Criterio operativo.** λ de Benettin ≥ 0.05, confirmado por una segunda
medida independiente: la pendiente del crecimiento logarítmico de la
separación antes de saturar (k = 1..26).

**Medido** (n = 5000, δ₀ = 10⁻⁸, r = 0.35, inicio (−0.7, 0.2)):

| ángulo | λ Benettin | pendiente separación (k = 1..26) |
|---|---|---|
| 0.4321 | 0.7475 ± 0.0141 | 0.7665 (R² > 0.95) |
| 1.1234 | 0.7468 ± 0.0142 | — |
| 1.5598 (lento) | 0.7539 ± 0.0141 | — |
| π/4 (regular) | 0.0018 ± 0.0002 | — |

Las dos medidas coinciden dentro de 0.02. El ángulo "lento" 1.5598
tiene el mismo λ que 0.4321: es caótico; lo lento es solo el transitorio
de F, no la dinámica.

### 1.3 Mezcla

**Definición.** Hay mezcla si las correlaciones decaen a cero y los
promedios temporales convergen a los promedios espaciales (ergodicidad,
teorema de Birkhoff): para casi toda condición inicial, la trayectoria
explora el espacio de fases con la medida invariante.

Tres consecuencias medibles, cada una con su referencia:

1. **El ángulo de la velocidad es uniforme en [0, 2π).** Test KS
   contra la uniforme. Consecuencia exacta: E[cos²φ] = 1/2.
2. **La autocorrelación de la velocidad decae.** C(τ) → 0; el primer
   lag con C < 1/e es 1 choque, τ_int(|z|) ≈ 1.35.
3. **La tasa de choques con el dispersor es la geométrica**
   (sección 2.3). El billar choca con el disco a ritmo constante.

**Criterio operativo de la referencia.** Mezclado si λ ≥ 0.05 y, a la
vez: KS p ≥ 0.01, |E[cos²] − 1/2| ≤ 0.02, primer lag con C < 1/e en
5 choques o menos, y |tasa − tasa geométrica| ≤ 0.02.

**Medido** (una trayectoria, n = 20000, r = 0.35):

| ángulo | KS D | KS p | E[cos²] | C_vx(1) | primer lag < 1/e |
|---|---|---|---|---|---|
| 0.4321 | 0.0093 | 0.064 | 0.5104 | −0.344 | 1 |
| 1.5598 | 0.0071 | 0.271 | 0.4940 | −0.329 | 1 |
| π/4 | 0.1250 | 2.5×10⁻²⁷² | 0.5000 | −0.000 | — |

Advertencia honesta: el p-valor KS supone muestras independientes;
los ángulos de choques consecutivos están débilmente
anticorrelacionados (C(1) ≈ −0.33), así que el p real es algo mayor
que el reportado. No cambia ningún veredicto (los p caóticos están
lejos del umbral 0.01 y el de π/4 está a 270 órdenes de magnitud).

## 2. Referencias conocidas

### 2.1 Sinaí (1970): ergodicidad y mezcla

Ya. G. Sinaí, "Dynamical systems with elastic reflections",
Russian Math. Surveys 25(2), 137–189 (1970). El billar dispersivo
es K-mezclante, luego mezclante y ergódico, para casi toda condición
inicial. **Qué garantiza:** que en el límite n → ∞ los promedios
temporales convergen y las correlaciones decaen. **Qué no dice:**
a qué velocidad, ni nada sobre una trayectoria finita de n = 20000,
ni sobre F o R. Por eso el detector necesita sus propios criterios
operativos además del teorema.

### 2.2 Young (1998): decaimiento exponencial de correlaciones

L.-S. Young, "Statistical properties of dynamical systems with some
hyperbolicity", Ann. of Math. (2) 147(3), 585–650 (1998). Decaimiento
exponencial de correlaciones para una clase de billares dispersivos
(horizonte finito). Nuestra caja tiene **horizonte infinito**: hay
corredores paralelos a las paredes (por ejemplo, vuelo horizontal a
y = 0.5) que nunca tocan el disco. El resultado fino para nuestra
geometría es el de Dahlqvist (1995/1996): en tiempo continuo, la
autocorrelación de la velocidad decae como C(t) ~ c(R)/t, no
exponencialmente. Consecuencia honesta: la "mezcla" que mide el
detector es en **índice de choque** (correlación muerta en 1 choque),
no en tiempo continuo, donde hay una cola ~1/t. No son lo mismo y
no se debe vender una como la otra.

### 2.3 La tasa de choques con el dispersor: predicción geométrica

Por la medida invariante del billar, la fracción de choques con el
disco es el cociente de perímetros (fórmula de la cuerda media):

$$\text{tasa} = \frac{P_{\text{disco}}}{P_{\text{total}}} = \frac{2\pi r}{8 + 2\pi r}, \qquad
\langle T_{\text{disco}} \rangle = \frac{A_{\text{libre}}}{2r}, \qquad
\langle \text{cuerda} \rangle = \frac{\pi A_{\text{libre}}}{8 + 2\pi r}$$

con A_libre = 4 − πr². No es un ajuste: es una predicción exacta de
la medida invariante. **Medido** (media del ensamble de 16 ángulos,
n = 20000 por ángulo; desviación estándar entre ángulos ~0.003):

| r | geométrica | media ensamble | diferencia |
|---|---|---|---|
| 0.20 | 0.1358 | 0.1359 | +0.0002 |
| 0.35 | 0.2156 | 0.2160 | +0.0004 |
| 0.45 | 0.2611 | 0.2617 | +0.0006 |

La predicción acierta a menos de 0.001 en los tres radios. Una sola
trayectoria fluctúa más (por ejemplo, 0.4321 con r = 0.20 da 0.1309
a n = 50000, dentro de la dispersión entre trayectorias), por eso
los tests usan tolerancia 0.01 para una trayectoria y el ensamble
para afirmar el acuerdo. Para r = 0.35: camino libre entre choques
con el dispersor 5.1645 (unidades de tiempo, |v| = 1) y cuerda media
1.1136; un retorno al disco tarda en media 4.64 choques.

### 2.4 El exponente de Lyapunov contra la literatura

**No existe un valor de literatura tabulado para λ por choque con
r = 0.35 en caja de lado 2.** Decir lo contrario sería inventarlo.
Lo más cercano que existe es la fórmula asintótica de Dahlqvist:

P. Dahlqvist, "The Lyapunov exponent in the Sinai billiard in the
small scatterer limit", arXiv:chao-dyn/9601007 (1996):

$$\lambda_{\text{mapa}} = -2\log(R') + C + O(R'\log^2 R'), \qquad
C = 1 - 4\log 2 + \frac{27}{2\pi^2}\zeta(3)$$

para el mapa de **disco a disco** (de un choque con el disco al
siguiente), en el límite R' → 0, con R' el radio en unidades del lado
de la caja. Tres diferencias con nuestro λ, que hay que convertir
antes de comparar: (i) es por retorno al disco, no por choque;
(ii) es asintótica (R' → 0) y aquí R' = 0.175 no es pequeño;
(iii) la caja de Dahlqvist es el cuadrado unidad (lado 1), la nuestra
es de lado 2. La conversión es λ_mapa = λ_por_choque / tasa.

**Medido** (r = 0.35): C = −0.1284; λ_mapa asintótico = 3.3576;
λ_mapa medido = 0.7475 / 0.2156 = 3.467. **Diferencia 3.3%.**
Es un acuerdo razonable para una fórmula asintótica fuera de su
régimen, no una verificación de precisión. Comprobación de
consistencia (fórmula de Abramov, algebraica, no evidencia
independiente): λ_flujo = λ_mapa / ⟨T_disco⟩ = 3.467 / 5.1645
= 0.671, igual que λ_por_choque / ⟨cuerda⟩ = 0.7475 / 1.1136
= 0.671, como debe ser.

## 3. Detector contra referencias (n = 20000, M = 8, δ = 10⁻⁸)

| caso | detector | referencia | coincide |
|---|---|---|---|
| π/4 (regular) | REGULAR | REGULAR | sí |
| 0.4321 (caótico) | CAÓTICO Y MEZCLADO | CAÓTICO Y MEZCLADO | sí |
| 1.5598 (lento) | CAÓTICO Y MEZCLADO | CAÓTICO Y MEZCLADO | sí |

Detalle (n = 20000):

| caso | λ | KS D / p | E[cos²] | tasa (geom 0.2156) | C_vx(1) | F | R |
|---|---|---|---|---|---|---|---|
| π/4 | 0.0018 | 0.1250 / 2.5×10⁻²⁷² | 0.5000 | 0.0000 | −0.000 | 0.5000 | 0.0000 |
| 0.4321 | 0.7475 | 0.0093 / 0.064 | 0.5104 | 0.2207 | −0.344 | 0.4985 | 0.4999 |
| 1.5598 | 0.7539 | 0.0071 / 0.271 | 0.4940 | 0.2170 | −0.329 | 0.4938 | 0.4999 |

Los tres casos coinciden. La función `comparar_casos` en
`src/formalizacion.py` reproduce esta tabla.

## 4. Hallazgos y discrepancias (reportados, no corregidos en silencio)

1. **F = 0.5 no distingue regular de caótico.** La órbita regular de
   π/4 da E[cos²] = 0.5 exacto (sus 4 ángulos tienen cos² = 1/2) y
   F = 0.5000 exacto. F → 1/2 es una firma de mezcla **solo** cuando
   ya hay choques con el dispersor; por sí solo también lo cumple una
   órbita regular. El detector ya lo maneja bien (regular =
   emitidos 0, no F = 0.5), pero la afirmación "F → 1/2 implica
   mezcla" es falsa sin esa condición. Queda corregida aquí: lo que
   distingue es la uniformidad del ángulo (KS) y los choques con el
   disco.
2. **Mezcla en índice de choque ≠ mezcla en tiempo continuo.**
   La correlación en índice de choque muere en 1 choque, pero en
   tiempo continuo hay cola ~1/t por el horizonte infinito
   (Dahlqvist). El veredicto "MEZCLADO" del detector es en índice
   de choque; no debe leerse como decaimiento exponencial en tiempo.
3. **El λ de la literatura no es directamente comparable.** La
   fórmula de Dahlqvist es por retorno al disco y asintótica en
   R' → 0. Convertida, coincide al 3.3%, pero no es una verificación
   de precisión y no debe citarse como tal.
4. **Piso de ruido de Benettin.** En π/4 el método da λ = 0.0018,
   no exactamente 0 (sesgo sistemático pequeño de la renormalización
   y del redondeo). Por eso el umbral de regularidad es 0.05 y no 0.
5. **El p-valor KS es aproximado.** Supone ángulos independientes;
   la anticorrelación C(1) ≈ −0.33 lo hace algo optimista. No cambia
   ningún veredicto.

## 5. Cómo reproducir

```bash
python3 src/formalizacion.py            # tabla detector vs referencia
python3 tests/test_formalizacion.py     # 14/14
```

Semillas y parámetros: ángulos 0.4321, π/4, 1.559773826730817 y 1.1234;
inicio (−0.7, 0.2); r = 0.35 (0.20 y 0.45 para la tasa); δ₀ = 10⁻⁸;
n = 5000 (Benettin), n = 20000 (trayectorias y KS); superposición
M = 8, δ = 10⁻⁸. No hay azar salvo el modelo nulo (semilla 3, en
`src/superposicion.py`). El p-valor KS es implementación propia
(serie de Kolmogorov, solo numpy), verificada contra scipy
(`scipy.stats.kstwobign`) en 5 puntos con acuerdo a 4 cifras.
