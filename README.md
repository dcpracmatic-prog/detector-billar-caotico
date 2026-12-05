# Detector de caos y mezcla — Billar de Sinaí

Aplicación práctica del proyecto de colisiones discretas.
Dada una trayectoria, dice si es **regular** o **caótica y mezclada**,
con dos números medidos, no con una opinión.

## Intención de fondo

El detector actúa **ipso facto, en superposición correlacionada**,
y la función de mínima acción dibuja la coherencia en el mismo
algoritmo. En términos del propio código, no de física cuántica:

- **Ipso facto:** nada le dice al algoritmo a dónde ir. Nadie le
  pone 0.5 como objetivo. Los vectores entran cada $\pi$ choques
  con el círculo, se cancelan con su opuesto si lo hay, y
  $R = \text{cancelaciones} / \text{emitidos}$ sale solo en 0.5.
  Es consecuencia, no consigna.
- **Superposición correlacionada:** corren $M=8$ trayectorias a la
  vez, casi iguales al inicio (ángulo base $+ j\cdot 10^{-8}$,
  la escala de Lyapunov del proyecto). No son independientes:
  comparten el mismo pool. Un vector emitido por cualquiera
  puede cancelarse con uno emitido por otra. Esa es la
  correlación. Con $M=1$ se recupera exactamente el detector
  de una sola trayectoria.
- **La mínima acción dibuja la coherencia:** la cancelación
  opuesta es el canal de mínima acción. Mientras corre, dibuja
  dos curvas en el mismo algoritmo: $C_{\text{fase}}(k) =
  |(1/M)\sum_j v_j(k)|$, que empieza en 1 y el caos la tira al
  nivel de fases aleatorias; y $R(k)$, que no se tira, se queda
  en 0.5. El canal sigue coherente aunque las velocidades ya no
  lo estén.

Medido, $M=8$, delta $10^{-8}$, 0.4321, $n=20{,}000$:
$R = 0.499909$ (5,490/10,982, pool final 2), $F$ media $= 0.498464$,
$C_{\text{fase}}$ inicial $1.0000$, media $0.3168$, RMS $0.3544$,
primer $k$ con $C < 0.5$ en $k=21$.

## Qué hace

- Simula un billar de Sinaí: una partícula rebota en una caja
  $[-1,1]^2$ con un círculo de radio $r$ en el centro.
  Todo se cuenta por choques $k$, sin tiempo.
- Möbius es el círculo: cada cruce de su costura (rayo $y=0$, $x>0$)
  cambia de lado, interno y luego externo.
- Cada $\pi$ choques con el círculo entra 1 vector dentro
  (la velocidad tras el rebote). Si hay uno opuesto en el pool,
  se cancela con el más opuesto y salen los dos.
- Calcula:
  - $F$: funcional de energía, $F \to 0.5$ si la energía se reparte.
  - $R = \text{cancelaciones} / \text{emitidos} \to 0.5$.
    Es la función estable: emitidos = pool final + 2·cancelaciones,
    el pool queda acotado (máximo ~11), así que el error es
    $\le 11/(2\cdot\text{emitidos}) \to 0$.

## La espiral zeta

Inspiración: el vídeo de la espiral zeta. Allí se ve la serie
eta, $\eta(s) = 1 - 1/2^s + 1/3^s - \dots$ (términos que se
cancelan), la espiral de $\zeta(\sigma + it)$ en el plano
complejo al crecer $t$, y abajo $|\zeta(\sigma + it)|$ contra
$t$ con los ceros marcados en $t = 14.13, 21.02, 25.01, 30.42,
32.94, 37.59, 40.92\dots$ En el vídeo: $\sigma = 0.51$ (fuera
de la línea), $t = 42.00$, $\min|\zeta| = 0.008$.

El mapa a nuestro algoritmo (`src/espiral.py`, gráfica
`espiral.png`):

| Vídeo | Detector |
|---|---|
| Serie alternada $\eta(s)$ | El pool: vectores que entran cada $\pi$ choques y se cancelan con su opuesto |
| Espiral $\zeta(\sigma + it)$ al crecer $t$ | Espiral $S_\sigma(k) = \sum$ vectores emitidos con peso $j^{-\sigma}$, al crecer $k$ |
| $\sigma = 0.5$, la línea crítica | $\sigma = 0.5$: la espiral se queda dando vueltas en un punto |
| Ceros: la espiral pasa por el origen | Ceros: mínimos locales de $\|z(k)\| < 0.05$, donde $z(k)$ es el fasor medio |
| $\|\zeta\|$ contra $t$, ceros en rojo | $\|z(k)\|$ contra $k$, ceros en rojo |

Medido, $M=8$, delta $10^{-8}$, $n=20{,}000$:

- $\sigma = 0.5$: $|S|$ final $4.81$, máx $6.01$. La espiral
  se queda dando vueltas.
- $\sigma = 0.51$ (el valor del vídeo): $|S|$ final $4.74$,
  máx $5.85$.
- $\sigma = 0$: $|S|$ final $30.79$, máx $79.21$. Se va caminando.
- $\sigma = 1.0$: $|S|$ final $2.69$, máx $2.74$.
- Ceros de $|z(k)|$: **375** por debajo de 0.05. Los primeros
  en $k = 112$ ($|z| = 0.030$), $123$ ($0.0078$), $241$, $271$,
  $288$, $294$. El segundo, $0.0078$, es del orden del
  $\min|\zeta| = 0.008$ del vídeo; es coincidencia de escala,
  no una prueba de nada.
- El pool vacío es el cero exacto del canal: el residuo es 0
  en 3,079 de 20,000 choques (15.4%).
- Control sesgado (ángulos en $[-0.3, 0.3]$, fuera de la línea):
  $|S|/\text{emitidos} = 0.985$, cero ceros. Se va caminando.

Uso: `python3 src/espiral.py`, con `--sigma 0` para ver cómo
se va caminando, `--sigma 0.5` para verla dar vueltas.

### Domesticar la ráfaga (detector corregido)

La suma cruda cuenta M veces cada ráfaga: las M trayectorias
casi iguales emiten vectores casi iguales. El detector
corregido agrupa los vectores emitidos en bloques de M
emisiones consecutivas y suma el vector promedio de cada
bloque, con peso $(\text{nº de bloque})^{-\sigma}$.

Medido, $n=20{,}000$, $\sigma=0.5$:

| | $\|S\|_{\text{máx}}$ cruda | $\|S_{\text{dom}}\|_{\text{máx}}$ |
|---|---|---|
| 2.0911, $r=0.45$, $M=8$ | 10.49 | 3.09 |
| 0.4321, $r=0.35$, $M=8$ | 6.01 | 1.60 |
| 2.0911, $r=0.45$, $M=1$ | 3.74 | 3.74 (idéntica) |

La caída de $\sim 10$ a $\sim 3$ confirma que la ráfaga era
la única responsable del centro lejos. Con $M=1$ la
domesticada es idéntica a la cruda, como debe ser.

### El límite de la ráfaga: $M=1$ a $32$

$|S|_{\text{máx}}$ con $\sigma=0.5$, ángulo 0.4321,
$n=20{,}000$: $M=1$: 1.49, $M=2$: 2.39, $M=4$: 4.39,
$M=8$: 6.01, $M=16$: 7.58, $M=32$: 10.38. Crece
aproximadamente como $\sqrt{M}$ (de $M=8$ a $M=32$,
$\times 1.73$ frente a $\times 2.0$ predicho). $R$ se queda
en $0.4999$–$0.5000$ y $F$ en $0.498$–$0.510$ en todos los $M$.

La domesticada no crece: $|S_{\text{dom}}|_{\text{máx}} =$
1.49, 1.57, 1.78, 1.60, 1.22, 1.07 en $M=1, 2, 4, 8, 16, 32$.
El detector corregido no depende de $M$.

### La prueba de fuego (GUE): Poisson-like, no GUE

Los espacios entre los 5,922 ceros de los 16 ángulos
(normalizados por su media, unfolding) dan varianza
**0.9957** (GUE 0.178, GOE 0.286, Poisson 1.000),
fracción $s<0.2$ de **0.1653** (GUE 0.009, Poisson 0.181),
fracción $s>2$ de **0.1256** (GUE 0.026, Poisson 0.135).
El histograma sigue a Poisson en todos los bines
(`gue.png`, `python3 src/gue.py`).

Veredicto honesto: **no hay GUE**. Los ceros son Poisson-like,
no exactamente Poisson: KS contra Poisson D=0.0344 (p=1.7e-06)
en 5,906 espacios, confirmado en GPU v3 (D=0.0358, 3,641,807
espacios); GUE rechazado de forma aplastante (D=0.2701 en CPU,
0.3108 en GPU). Tiene sentido: el tiempo de correlación del
fasor (~1.5 choques) es mucho menor que el espaciamiento medio
entre ceros (~53), así que los ceros no se "ven" entre sí y los
espacios no tienen memoria. (El ~20 que aparecía antes es el
tiempo de decoherencia del haz, no el tiempo de correlación.)
Los ceros de Riemann tienen GUE por estructura espectral
profunda; los mínimos de nuestro fasor clásico, no.
El resultado publicable aquí es el negativo, medido con
5,906 espacios: el billar clásico da Poisson-like, no GUE.

### Pitágoras para detectar memoria

Para cada par de ceros consecutivos: $\Delta k$ (tiempo entre
ceros) y $\Delta z = |z_{i+1} - z_i|$ (distancia en el plano
complejo entre los fasores de esos ceros), ambos normalizados
por su media. Hipotenusa $D = \sqrt{\Delta k^2 + \Delta z^2}$.

Medido, 5,906 pares, 16 ángulos (`src/pitagoras.py`,
`pitagoras.png`):

- Correlación $\Delta k$ vs $\Delta z$: Pearson $r = 0.0105$,
  Spearman $\rho = -0.0067$. Control remezclado: $r = -0.0069$.
- Medias condicionales de $\Delta z$ por bin de $\Delta k$:
  1.0201, 0.9990, 0.9867, 0.9987, 1.0039. Planas en 1.00.
- **Hipotenusa $D$ medida: media 1.5598, std 0.8857, CV 0.5679.**
  **$D$ remezclada (20×): std 0.8863, CV 0.5683.** La medida
  está a $-0.31$ sigmas del control. El histograma de $D$
  coincide bin por bin con el remezclado.
- Si hubiera compensación total ($\Delta k + \Delta z = 2$),
  $D$ tendría CV $\sim 0.39$, mucho más angosta. Medido: 0.568.

Veredicto: **no hay memoria oculta**. Ni hipérbola ni elipse:
tiempo y espacio no se hablan. Poisson se mantiene firme
también en esta prueba.

Ojo honesto: la nube del scatter NO es circular aunque no
haya nada, porque los catetos tienen marginales distintas
($\Delta k$ exponencial, std 1.0; $\Delta z$ tipo Rayleigh,
std 0.47). La nube es alargada en X por construcción. Lo que
decide no es la forma visual, son los números: correlación
$\sim 0$ y $D$ igual que el control remezclado.

### Pitágoras 3D: tiempo, radio y fase

El test 2D extendido a tres catetos ortogonales
(`src/pitagoras3d.py`, `pitagoras3d.png`):

- $\Delta k$: tiempo entre ceros consecutivos.
- $\Delta r = \bigl||z_{i+1}| - |z_i|\bigr|$: diferencia de
  módulos, ortogonal al ángulo.
- $\Delta\theta = |\arg(z_{i+1}/z_i)|$: ángulo entre los
  fasores, en $[0, \pi]$.
- $D_3 = \sqrt{\Delta k_n^2 + \Delta r_n^2 + \Delta\theta_n^2}$,
  cada cateto normalizado por su media.

Medido, 16 ángulos, M=8, $\sigma=0.5$:

| n | pares | $D_3$ media | CV medida | CV remezclado | diff |
|---|---|---|---|---|---|
| 15,000 | 4,437 | 2.0073 | 0.4575 | 0.4581 ± 0.0024 | −0.25 σ |
| 20,000 | 5,906 | 2.0071 | 0.4621 | 0.4615 ± 0.0022 | +0.24 σ |

Correlaciones (n=20,000): $\Delta k$ vs $\Delta r$ 0.0064,
$\Delta k$ vs $\Delta\theta$ 0.0100, $\Delta r$ vs
$\Delta\theta$ −0.0014. Medias condicionales de $\Delta r$ y
$\Delta\theta$ por bin de $\Delta k$: planas en 1.00. El
histograma de $D_3$ coincide bin por bin con el remezclado.

Veredicto: **independencia total en las tres coordenadas**.
No hay memoria oculta en tiempo, radio ni fase. Poisson se
mantiene en 3D, igual que en 2D.

Dos matices honestos:

- **$\Delta\theta$ es ruido uniforme por construcción.**
  Los dos fasores de un par de ceros son casi cero
  ($|z| < 0.05$), así que el ángulo entre ellos es uniforme
  en $[0, \pi]$: std medida 0.5785, uniforme predice
  $1/\sqrt{3} = 0.5774$. El cateto $\theta$ no aporta
  información más allá de la uniformidad; el test sigue
  siendo válido, pero no hay que leerle más.
- **La comparación con Nicómaco es solo una analogía.**
  El resultado 3D es Pitágoras (suma de cuadrados de
  variables independientes), no la identidad de Nicómaco
  (pesos que suman $n^3$). Son dos ideas distintas que
  comparten la palabra "suma", nada más.
- La corrida independiente de Arturo a n=15,000 dio 4,384
  pares y CV 0.4518 (remezclado 0.4534, −0.52 σ): mismo
  veredicto, números dentro del ~1%. La diferencia pequeña
  en el conteo de pares viene de su copia local del código,
  como ya pasó con el ensamble descentrado.

## Nicómaco aplicado a la suma de fases

La identidad de Nicómaco, $n^3 = \sum_{j=1}^{n} (n^2 - n + 2j - 1)$,
es el mismo peso que ya usa $F$ (Galperin), pero aquí pesa
fases, no energías (`src/nicomaco.py`, `nicomaco.png`).

Dos formas, que resultan ser la misma medición:

- $Z_{\text{Nic}}(n) = \frac{1}{n^3} \sum_{j=1}^{n} e^{i\phi_j}
  (n^2 - n + 2j - 1)$: los pesos suman exactamente $n^3$, así
  que $|Z_{\text{Nic}}| \le 1$ siempre. Todos los choques pesan
  casi igual ($\sim 1/n$) con una rampa lineal leve hacia los
  últimos. Es el peso temporal inverso de $S_\sigma$: en
  $S_{0.5}$ el peso $j^{-0.5}$ ancla la suma al arranque y va
  apagando el presente; aquí todos pesan parecido.
- $S_{\text{Nic},0.5}(n) = \sum_{j=1}^{n} e^{i\phi_j}
  (n^2 - n + 2j - 1)^{-0.5}$: cada término pesa $\sim 1/n$.

Medido, M=8, n=20,000 choques, ~11,000 emisiones:

| ángulo | $\|Z_{\text{Nic}}\|$ final | $1/\sqrt{n_e}$ | $\|S_{0.5}\|$ final |
|---|---|---|---|
| 0.4321 | 0.0028 | 0.0095 | 4.81 |
| 1.1234 | 0.0047 | 0.0095 | 6.10 |
| 1.5598 | 0.0071 | 0.0096 | 3.26 |
| 2.0911 | 0.0038 | 0.0095 | 3.74 |

El colapso es real: $\|Z_{\text{Nic}}\|$ cae de 0.02–0.12 (100
emisiones) a 0.003–0.007 (11,000 emisiones), siguiendo
$1/\sqrt{n}$ dentro de un factor ~3 en cada punto, mientras
$\|S_{0.5}\|$ se queda en 3–6 todo el tiempo. La pendiente
log-log es ruidosa ($-0.25$ a $-0.74$ según el ángulo): el
$1/\sqrt{n}$ se confirma en magnitud, no como pendiente limpia
en una sola corrida.

Tres matices honestos, medidos:

1. **$Z_{\text{Nic}}$ es casi el promedio simple.**
   $\|Z_{\text{Nic}} - Z_{\text{simple}}\| = 0.00000$ a 5
   decimales en los 4 ángulos. La rampa de Nicómaco no añade
   nada medible sobre promediar sin más. La inversión de
   memoria es real en dirección (todos pesan igual, contra el
   anclaje al arranque de $S_{0.5}$), pero el peso exacto de
   Nicómaco no cambia el número.
2. **$S_{\text{Nic},0.5}$ coincide con $Z_{\text{Nic}}$.**
   En caos: 0.0028 = 0.0028, 0.0047 = 0.0047, en los 4 ángulos
   y en los controles. En caos colapsa como $1/\sqrt{n}$, **no**
   se queda en O(1): el O(1) es solo el techo coherente, que
   se alcanza cuando las fases están alineadas (control de
   fase constante: $\|S_{\text{Nic},0.5}\| = 1.0000$ exacto).
   Las dos formas son el mismo detector.
3. **La órbita regular $\pi/4$ también da 0, y exacto.**
   Con la fase de la velocidad en cada choque,
   $\|Z_{\text{Nic}}\| = \sqrt{2}/n^2$ exacto (3.5e-9 a
   n=20,000, pendiente log-log $-2.000$), porque sus 4 fases
   (45°, 135°, 225°, 315°) suman 0 en cada ciclo y solo queda
   el residuo del gradiente de pesos. Colapsa incluso más
   rápido que el caos ($1/\sqrt{n}$).
   $Z_{\text{Nic}}$ mide la media del fasor, no el caos en sí:
   distingue caos de orden con media no nula, no de orden con
   media cero.

Controles sintéticos (11,070 fases): fase constante
$\|Z_{\text{Nic}}\| = 1.0000$ exacto; fase sesgada en
$[-0.3, 0.3]$, $\|Z_{\text{Nic}}\| = 0.9848$ ($=\sin 0.3 / 0.3$);
fase al azar, $\|Z_{\text{Nic}}\| = 0.0086$ frente a
$1/\sqrt{n} = 0.0095$.

Como detector práctico, el CLI ya reporta $\|Z_{\text{Nic}}\|$
junto a F y R: $\sim 0$ en caos mezclado, $\sim 1$ en orden con
media no nula, con la advertencia de $\pi/4$ escrita al lado.

Límites honestos: es una analogía de diagnóstico, no una
afirmación sobre la hipótesis de Riemann. Nuestros "ceros" son
mínimos de $|z(k)|$, no ceros de $\zeta$. $\sigma$ es un
exponente de peso que elegimos, no el $\sigma$ de Riemann.
Lo que sí mide es lo mismo que el vídeo muestra: si la espiral
se queda dando vueltas cerca de un punto (en la línea) o se va
caminando (fuera de la línea).

## Barrido de semillas

Parametrización sobre los valores semilla (`src/barrido.py`,
resultados en `barrido.csv`): 17 ángulos × 3 radios ($r = 0.20,
0.35, 0.45$) con $M=8$, delta $10^{-8}$, $n=10{,}000$, más 2
posiciones iniciales. **53 combinaciones, 50 caóticas.**

| | Mín | Máx |
|---|---|---|
| $R$ (caóticos) | 0.498867 | 0.500000 |
| $F$ (caóticos) | 0.487668 | 0.505951 |
| Ceros por 1,000 choques | 16.6 | 20.7 |
| Emitidos, $r=0.20$ / $0.35$ / $0.45$ | ~3,464 | ~6,643 |

**Lo que salió, y qué significa:**

- **Nada rompe el detector.** En las 50 combinaciones caóticas
  $R$ se queda a menos de 0.0012 de 0.5, siempre hay ceros
  (16.6–20.7 por cada 1,000 choques), y la posición inicial no
  cambia nada ($R = 0.499816$ y $0.499817$ en $(0.5, 0.5)$ y
  $(0.8, -0.8)$). Los únicos regulares son $\pi/4$ en los tres
  radios: sin emisiones, sin espiral.
- **Los dos $F$ más lentos cierran con más $n$.** Ángulo 4.2490,
  $r=0.20$: $F = 0.487668$ a $n=10{,}000$, $0.498717$ a $50{,}000$,
  $0.499506$ a $100{,}000$. Ángulo 1.5598, $r=0.35$: $0.489793$
  a $10{,}000$, $0.497030$ a $50{,}000$. Son transitorios lentos,
  como el 1.5598 ya conocido, no desviaciones reales.
- **La revelación: el centro lejos es efecto de ráfaga.**
  La espiral más lejos del origen es ángulo 2.0911, $r=0.45$:
  $|S|_{\text{máx}} = 10.15$, $|S|_{\text{final}} = 10.00$ a
  $n=10{,}000$, y se queda en $10.68$ a $n=50{,}000$ (no sigue
  creciendo). No es propiedad del ángulo: con $M=1$ el mismo
  ángulo da $|S|_{\text{máx}} = 3.59$. Es la superposición:
  las 8 trayectorias casi iguales emiten vectores casi iguales
  en ráfagas de 8, y eso infla $|S|$. Monte Carlo lo confirma:
  con bloques de 8 ángulos iguales, $|S|_{\text{máx}}$ media
  $9.29$; con bloques de 1, media $3.34$. La distancia del
  centro la pone la ráfaga, no la semilla.

Uso: `python3 src/barrido.py` (completo, ~1 min),
`python3 src/barrido.py --n 5000` (rápido).

## Veredicto

- **REGULAR:** 0 choques con el círculo (por ejemplo ángulo $\pi/4$).
  No hay canal, $R = 0$.
- **CAÓTICO Y MEZCLADO:** $|R-0.5| \le 0.02$ y $|F-0.5| \le 0.02$.
- **CAÓTICO, SIN MEZCLAR TODAVÍA:** hay choques, pero $F$ o $R$
  todavía lejos de $0.5$. Sube $n$, el error cae como $1/\sqrt{n}$.

## Uso

### Aplicación web (sin instalar nada)

Abre `app/index.html` en el navegador. Mueve ángulo, radio y
choques, pulsa **Correr** y lee el veredicto, $F$ y $R$.

### Línea de comandos

```bash
pip install -r requirements.txt
python3 src/detector.py
python3 src/detector.py --angulo 1.1234 --n 20000 --r 0.35
python3 src/detector.py --angulo 0.7853981633974483 --n 20000
```

### Pruebas

```bash
python3 -m pytest tests/ -q
# o sin pytest:
python3 tests/test_detector.py
```

## Resultados medidos

| Caso | $F$ | $R$ | Veredicto |
|---|---|---|---|
| 0.4321, $n=20{,}000$, $r=0.35$, $M=8$, delta $10^{-8}$ | 0.498464 | 0.499909 | Caótico y mezclado |
| 0.4321, $n=20{,}000$, $r=0.35$, $M=1$ | 0.510440 | 0.500000 | Caótico y mezclado |
| 0.4321, $n=50{,}000$, $r=0.35$, $M=1$ | 0.504455 | 0.499855 | Caótico y mezclado |
| 1.1234, $n=20{,}000$, $r=0.35$, $M=1$ | 0.483612 | 0.499628 | Caótico y mezclado* |
| $\pi/4$, $n=20{,}000$, $r=0.35$, $M=1$ | 0.500000 | 0.000000 | Regular |

Ojo: $\pi/4$ es regular solo exacto y solo, y con umbral medido.
En superposición con delta $10^{-4}$ las otras 7 trayectorias
ya no son $\pi/4$ exacto, tocan el círculo y el conjunto es
caótico y mezclado ($R = 0.499945$, $F = 0.498934$). Pero con
delta $10^{-8}$ o $10^{-6}$ el haz sigue sin tocar el círculo
(emitidos $= 0$, REGULAR), incluso a $n = 100{,}000$ con
delta $10^{-8}$. La isla regular aguanta perturbaciones chicas
y se rompe entre $10^{-6}$ y $10^{-4}$.

## Auditoría 2026-12-05: lo que R es y lo que no es

1. **$1/\sqrt{M}$ es RMS, no piso.** $C_{\text{fase}}$ está
   normalizada a $[0,1]$ (norma de la media de $M$ vectores
   unitarios). Para $M$ fases aleatorias, $E|C|^2 = 1/M$, así
   que el RMS es $1/\sqrt{M} = 0.3536$ en $M=8$. La media de
   $|C|$ es menor que el RMS (Jensen): Monte Carlo con 200,000
   muestras da media $0.3166$, desviación $0.1592$, y el 62% de
   las muestras cae por debajo de $1/\sqrt{8}$. La $C_{\text{fase}}$
   medida es media $0.3170$, desviación $0.1585$, RMS $0.3544$:
   indistinguible de fases aleatorias. Que la media esté por
   debajo de $0.3536$ es lo esperado, no una anomalía.
2. **Delta no cambia R, solo el tiempo de decoherencia.**
   Medido, $M=8$, $n=20{,}000$: $R = 0.499909$ en delta $10^{-8}$,
   $10^{-7}$ y $10^{-4}$, $0.500000$ en $10^{-6}$ y $10^{-2}$.
   El primer $k$ con $C < 0.5$ sí depende de delta: 21 en
   $10^{-8}$, 18 en $10^{-7}$, 12 en $10^{-6}$, 9 en $10^{-4}$,
   2 en $10^{-2}$, como $\ln(1/\delta)/\lambda$ con
   $\lambda \approx 0.75$ (para $10^{-8}$ predice $\approx 24$,
   medido 21). El delta $10^{-4}$ solo adelanta la decoherencia
   unos 12 choques frente a $10^{-8}$; a $k=100$ todas ya están
   decoheridas. Por eso el valor por defecto ahora es $10^{-8}$,
   la escala de Lyapunov del proyecto. $R$ lo domina el balance
   del pool, no delta.
3. **Consecuencia emergente vs identidad del pool.**
   Identidad, siempre exacta: $R = 1/2 - \text{pool}/(2\cdot
   \text{emitidos})$. $R \approx 0.5$ equivale a pool $\ll$
   emitidos. Lo no trivial es que el pool se quede acotado
   (media $\sim 2$, máx $\sim 11$) mientras los emitidos crecen
   a miles. Y el modelo nulo lo separa: vectores con ángulo
   uniforme aleatorio, misma regla, sin billar, dan el mismo
   $R$ ($0.499910$ con 11,070 emitidos, pool final 2). Así que
   $R$ es estructura del mecanismo de cancelación con ángulos
   repartidos, no una ley propia de la dinámica del billar.
   Lo que aporta el billar es repartir los ángulos
   ($|\text{media } e^{i\phi}| = 0.0042$) y chocar con el
   círculo a ritmo constante ($\sim 22\%$ de los choques).
4. **Tests del haz y de $\pi/4$.** Las 11 pruebas cubren
   explícitamente: (a) $M=1$ reproduce exactamente el caso sin
   acoplamiento (emitidos, cancelaciones, $F$ con los mismos
   pesos de Galperin, coherencia); (b) el haz con $\pi/4$
   cambia de REGULAR a caótico/mezclado al perturbar con
   delta $10^{-4}$, y con umbral medido: con delta $10^{-8}$
   o $10^{-6}$ sigue REGULAR (emitidos $= 0$), incluso a
   $n = 100{,}000$; (c) el ángulo casi vertical 1.5598 rad no
   rompe nada nuevo: en superposición cierra mejor que solo
   ($M=8$, $n=20{,}000$: $R = 0.499909$, $F = 0.493826$;
   $M=1$: $R = 0.499638$, $F = 0.494046$). El haz promedia la
   trayectoria lenta.

\* En $n=20{,}000$ el ángulo 1.1234 da $F=0.4836$, a $0.016$ de $0.5$,
dentro del umbral $0.02$ del detector. En $n=50{,}000$ da $F$ más
cerca de $0.5$.

En 16 ángulos, $n=20{,}000$: $R = 0.4994 \pm 0.0006$,
$F = 0.5014 \pm 0.0052$. $R$ es la medida más estable de todas
las probadas (std/media $0.0013$).

## Estructura

```
detector-billar-caotico/
  README.md
  requirements.txt
  app/index.html      # aplicación web, sin dependencias
  LICENSE             # MIT
  articulo-arxiv.pdf  # artículo completo para arXiv, EN INGLÉS (19 páginas, 7 figuras)
  MEDICIONES.md       # auditoría: conjunto independiente de 12 mediciones
  FORMALIZACION.md    # definiciones, referencias y detector contra criterios
  gue_refuerzo.md     # refuerzo GUE: bootstrap por bloques, sensibilidad al umbral
  .src-arxiv/index.html  # fuente editable del artículo
  arxiv-submission.zip  # envío a arXiv: .tex + .bbl + .bib + 7 figuras
  arxiv/            # fuente LaTeX (.tex, .bib, .bbl) y PDF compilado (16 páginas)
  arxiv/articulo-arxiv-es.pdf  # versión anterior del artículo, en español (guardada)
  kaggle/           # notebook GPU de la validación de escalas (T4, 3,642,807 ceros)
  kaggle/salida-v3-gpu.txt  # log completo de la corrida GPU v3 (189 s, semilla 20261205)
  kaggle/detector-tiempo-correlacion-espaciado-gpu-v3-ejecutado.ipynb  # notebook EJECUTADO v3 (13 celdas, registro histórico)
  correlacion.png   # Figura 6 (GPU): C_z(tau), cae a 1/e en el lag 1
  histograma-espaciados.png  # Figura 7 (GPU): histograma de 3,641,807 espaciados vs exp(-s)
  informe-efecto-rafaga-pitagoras.pdf  # el documento: el engaño de la ráfaga y Pitágoras
  .src/index.html     # fuente editable del informe
  espiral.png         # la espiral S_sigma y |z(k)| con ceros
  gue.png             # histograma de espacios entre ceros vs GUE/GOE/Poisson
  pitagoras.png       # scatter Δk vs Δz, medias condicionales, D vs remezclada
  fig_scatter.png     # figura 1 del informe: scatter Δk vs Δz
  fig_barras.png      # figura 2 del informe: medias condicionales
  fig_histograma.png  # figura 3 del informe: D medida vs remezclada
  nicomaco.png        # Z_Nic colapsa como 1/sqrt(n), S_0.5 no
  pitagoras3d.png     # D3 medida vs remezclada, medias condicionales
  barrido.csv         # 53 combinaciones del barrido de semillas
  src/sinai.py        # núcleo: paso, F, R, pool pi
  src/superposicion.py  # M trayectorias, pool compartido, C_fase y R(k)
  src/espiral.py      # la espiral zeta: S_sigma, ceros, espiral domesticada
  src/gue.py          # prueba de fuego: espacios entre ceros vs GUE
  src/pitagoras.py    # Pitágoras: Δk vs Δz, hipotenusa D vs control
  src/pitagoras3d.py  # Pitágoras 3D: Δk, Δr, Δθ, hipotenusa D3
  src/nicomaco.py     # Nicómaco sobre fases: Z_Nic, S_Nic,sigma
  src/barrido.py      # barrido de semillas: ángulos x radios x inicios
  src/detector.py     # CLI + veredicto (ahora también reporta |Z_Nic|)
  tests/test_detector.py
  tests/test_espiral.py
  tests/test_nicomaco.py
  tests/test_pitagoras3d.py
  tests/test_simulador.py    # los 4 bugs de paso y su verificación (16 pruebas)
  tests/test_gue.py          # KS reproducible, bootstrap, sensibilidad (10 pruebas)
  tests/test_formalizacion.py  # definiciones, referencias, detector vs criterios (14 pruebas)
```
