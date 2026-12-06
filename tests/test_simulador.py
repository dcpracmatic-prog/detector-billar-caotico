"""Pruebas del simulador (paso): conservación, no penetración,
casos límite y reversibilidad.

Correr con: python3 tests/test_simulador.py
(pytest no está instalado en este entorno.)

Tolerancias: cada una lleva su justificación en el comentario.
La idea que las une: el paso es una isometría en aritmética exacta
(reflexiones) y una involución exacta salvo redondeo; todo lo que
se desvía de eso es redondeo float64 (eps = 2.2e-16) amplificado,
como mucho, por el caos (e^{lambda*n}, lambda ~ 0.75/choque).

Bugs encontrados por estas pruebas y corregidos en src/sinai.py
(ver docs/measurements.md, «Cambios de código»):
- ángulo 0: división por cero -> ty = -inf, posición -inf/nan.
- esquina exacta: solo se invertía una componente y se tragaba un
  paso de tiempo cero.
- r = 0: un rayo que pasara por el origen registraba un choque
  fantasma con un dispersor-punto.
- reversibilidad: la guarda 1e-9 en t1 bloqueaba el re-choque en
  t ~ 0 al invertir, y el paso de pared al invertir se tragaba un
  choque; la vuelta fallaba en O(1) aunque el paso fuera correcto
  hacia adelante.
"""
import math
import sys

import numpy as np

sys.path.insert(0, "src")
from sinai import paso, correr
from superposicion import correr_superposicion

EPS = 2.2e-16
LAM = 0.75


def _corre(n, angulo, r_disp=0.35, inicio=(-0.7, 0.2)):
    """Corre n choques paso a paso y devuelve (pos, vel, disp, ex)."""
    pos = np.array(inicio, dtype=float)
    vel = np.array([math.cos(angulo), math.sin(angulo)], dtype=float)
    disp = []
    for _ in range(n):
        pos, vel, d = paso(pos, vel, r_disp)
        disp.append(d)
    return pos, vel, disp


# (a) Conservación de energía -------------------------------------------

def test_energia_rapidez_uno_en_cada_choque():
    """|v| = 1 en cada choque: el rebote es elástico (reflexión).
    Medido: max||v|-1| = 7e-14 en 20,000 choques. La tolerancia
    1e-12 tiene ~15x de margen: cada reflexión mete ~1e-16 de
    redondeo y la deriva acumulada es un paseo aleatorio ~sqrt(n)
    x 1e-16 ~ 1.4e-14 a n = 20,000."""
    for ang in [0.4321, 1.1234, 1.559773826730817, 2.091131581594794]:
        for r in [0.35, 0.45]:
            pos = np.array([-0.7, 0.2])
            vel = np.array([math.cos(ang), math.sin(ang)])
            mx = 0.0
            for _ in range(20000):
                pos, vel, _ = paso(pos, vel, r)
                mx = max(mx, abs(np.linalg.norm(vel) - 1.0))
            assert mx < 1e-12, (ang, r, mx)


# (b) Conservación de velocidad -----------------------------------------

def test_rebote_pared_conserva_rapidez_y_una_componente():
    """Rebote en pared x: vx cambia de signo, vy queda idéntica
    bit a bit (no es un cálculo nuevo, es la misma componente).
    Caso construido a mano, sin caos de por medio."""
    pos, vel, d = paso(np.array([0.5, 0.0]), np.array([0.6, 0.8]), 0.35)
    assert not d
    assert vel[0] == -0.6 and vel[1] == 0.8
    assert abs(np.linalg.norm(vel) - 1.0) < 1e-15
    pos, vel, d = paso(np.array([0.0, 0.5]), np.array([0.6, 0.8]), 0.35)
    assert not d
    assert vel[0] == 0.6 and vel[1] == -0.8
    assert abs(np.linalg.norm(vel) - 1.0) < 1e-15


def test_rebote_circulo_conserva_rapidez_e_invierte_la_normal():
    """Rebote en el círculo: v' = v - 2(v.n)n. Caso construido:
    de (0.8, 0) con (-1, 0) se choca en (0.35, 0), normal (1, 0),
    y sale (1, 0). La componente normal cambia de signo y la
    tangencial queda igual."""
    pos, vel, d = paso(np.array([0.8, 0.0]), np.array([-1.0, 0.0]), 0.35)
    assert d
    assert abs(pos[0] - 0.35) < 1e-12 and abs(pos[1]) < 1e-12
    assert vel[0] == 1.0 and vel[1] == 0.0
    # En una corrida: en cada choque con dispersor la componente
    # normal se invierte y la tangencial queda, a 1e-12 (redondeo).
    pos = np.array([-0.7, 0.2])
    vel = np.array([math.cos(0.4321), math.sin(0.4321)])
    for _ in range(20000):
        vb = vel.copy()
        pos, vel, d = paso(pos, vel, 0.35)
        if d:
            n = pos / np.linalg.norm(pos)
            assert abs(np.dot(vel, n) + np.dot(vb, n)) < 1e-12
            tang_antes = vb - np.dot(vb, n) * n
            tang_desp = vel - np.dot(vel, n) * n
            assert np.linalg.norm(tang_desp - tang_antes) < 1e-12
        else:
            # Pared: cambia exactamente una componente (o las dos
            # solo en esquina exacta); la otra queda bit a bit.
            a = (vel[0] == vb[0] and vel[1] == -vb[1])
            b = (vel[0] == -vb[0] and vel[1] == vb[1])
            c = (vel[0] == -vb[0] and vel[1] == -vb[1])
            assert a or b or c, (vb, vel)


def test_paso_no_modifica_sus_argumentos():
    """Entre choques la velocidad no cambia: paso no toca los
    arreglos que recibe (antes la rama de pared mutaba vel)."""
    pos = np.array([-0.7, 0.2])
    vel = np.array([math.cos(0.4321), math.sin(0.4321)])
    pos0, vel0 = pos.copy(), vel.copy()
    paso(pos, vel, 0.35)
    assert np.array_equal(pos, pos0) and np.array_equal(vel, vel0)


# (c) Ausencia de penetración del dispersor ------------------------------

def test_sin_penetracion_del_dispersor():
    """Tras cada choque |p| >= r - tolerancia. Medido el peor caso:
    min(|p| - r) = -8.0e-13 en 30 ángulos x 50,000 choques con
    r = 0.45. El mecanismo es redondeo amplificado en choques
    rasantes: el error en t1 es ~eps/(4*sqrt(disc)) y disc -> 0
    al rozar el círculo. La tolerancia 1e-9 está 1000x por encima
    del peor caso medido y 1e8x por debajo de r; un bug real
    (atravesar el círculo) daría penetración O(0.01)."""
    for ang in [0.4321, 1.1234, 1.559773826730817, 2.091131581594794, 0.7]:
        for r in [0.35, 0.45]:
            pos = np.array([-0.7, 0.2])
            vel = np.array([math.cos(ang), math.sin(ang)])
            mn = 0.0
            for _ in range(20000):
                pos, vel, _ = paso(pos, vel, r)
                mn = min(mn, float(np.linalg.norm(pos)) - r)
            assert mn > -1e-9, (ang, r, mn)


def test_rasante_sobre_el_circulo_no_entra():
    """Rayo que pasa a distancia d del origen desde (0, 0.9):
    d = 0.9*|vx|. Con d = 0.34 < r roza y choca; con d = 0.36 > r
    no toca el círculo. En ambos casos nunca queda dentro."""
    for d, debe_chocar in [(0.34, True), (0.36, False)]:
        vx = d / 0.9
        vel = np.array([vx, -math.sqrt(1 - vx ** 2)])
        pos, vel2, choc = paso(np.array([0.0, 0.9]), vel, 0.35)
        assert choc == debe_chocar, (d, choc)
        assert float(np.linalg.norm(pos)) >= 0.35 - 1e-9
    # Sobre el círculo moviéndose tangente: no es choque (v.n = 0,
    # la reflexión sería identidad) y sale sin entrar.
    pos, vel, choc = paso(np.array([0.0, 0.35]), np.array([1.0, 0.0]), 0.35)
    assert not choc
    assert float(np.linalg.norm(pos)) >= 0.35 - 1e-12


# (d) Casos límite --------------------------------------------------------

def test_r_cero_sin_dispersor():
    """r = 0 significa sin dispersor: 0 choques con el círculo en
    20,000 choques, incluso con el ángulo que apunta exacto al
    origen (antes registraba 1 choque fantasma con el
    dispersor-punto). Sin dispersor la órbita es regular de caja
    y |vx| es constante, así que F = cos^2(ángulo) exacto (a
    1e-16 medido), NO 0.5: la equipartición la da el caos del
    dispersor, no la caja sola."""
    for ang in [0.4321, 1.1234, math.atan2(-0.2, 0.7)]:
        r = correr(n=20000, angulo=ang, r_disp=0.0)
        assert r["choques_dispersor"] == 0, (ang, r)
        assert r["emitidos"] == 0
        assert abs(r["F"] - math.cos(ang) ** 2) < 1e-12, (ang, r["F"])


def test_pi_cuarto_regular():
    """Ángulo pi/4: órbita regular, nunca toca el círculo."""
    r = correr(n=20000, angulo=math.pi / 4, r_disp=0.35)
    assert r["choques_dispersor"] == 0
    assert r["emitidos"] == 0
    assert r["R"] == 0.0


def test_angulo_cero_recta():
    """Ángulo 0: vel = (1, 0) exacto. Antes rompía el simulador
    (ty = -inf, posición -inf/nan). El primer paso choca con el
    dispersor en (-sqrt(r^2 - 0.2^2), 0.2): hasta ahí y es
    exactamente 0.2. Después vy ya no es 0 (el rebote circular
    la cambia), pero todo sigue finito y |v| = 1."""
    pos, vel, d = paso(np.array([-0.7, 0.2]), np.array([1.0, 0.0]), 0.35)
    assert d
    assert abs(pos[0] + math.sqrt(0.35 ** 2 - 0.2 ** 2)) < 1e-12
    assert pos[1] == 0.2
    pos = np.array([-0.7, 0.2])
    vel = np.array([1.0, 0.0])
    for _ in range(200):
        pos, vel, _ = paso(pos, vel, 0.35)
        assert np.all(np.isfinite(pos)) and np.all(np.isfinite(vel))
        assert abs(np.linalg.norm(vel) - 1.0) < 1e-12


def test_angulo_pi_medio_recta():
    """Ángulo pi/2: recta vertical x = -0.7, que nunca toca el
    círculo (|x| = 0.7 > r). cos(pi/2) = 6.12e-17, no 0 exacto:
    x deriva ~5e-17 por choque, ~1e-12 en 20,000 choques, por
    eso la tolerancia es 1e-9 y no 0."""
    pos = np.array([-0.7, 0.2])
    vel = np.array([math.cos(math.pi / 2), math.sin(math.pi / 2)])
    hits = 0
    for _ in range(20000):
        pos, vel, d = paso(pos, vel, 0.35)
        hits += d
        assert abs(pos[0] + 0.7) < 1e-9, pos
    assert hits == 0


def test_n_igual_uno():
    """n = 1: el primer choque es con la pared x = 1 (t = 1.872,
    sin dispersor), así que F = pesos[0]*ex[0]/1 = cos^2(0.4321),
    emitidos 0 y R 0."""
    r = correr(n=1, angulo=0.4321, r_disp=0.35)
    assert r["choques_dispersor"] == 0
    assert r["emitidos"] == 0 and r["R"] == 0.0
    assert abs(r["F"] - math.cos(0.4321) ** 2) < 1e-12


def test_esquina_invierte_las_dos_componentes():
    """Esquina exacta: de (0, 0) con (a, a) se llega a (1, 1) y
    deben invertirse LAS DOS componentes. Antes solo se invertía
    una y se tragaba un paso de tiempo cero (la órbita tardaba
    3 pasos por ciclo en vez de 2)."""
    a = 0.7071067811865476
    pos, vel, d = paso(np.array([0.0, 0.0]), np.array([a, a]), 0.35)
    assert not d
    assert abs(pos[0] - 1.0) < 1e-12 and abs(pos[1] - 1.0) < 1e-12
    assert vel[0] == -a and vel[1] == -a
    pos, vel, d = paso(pos, vel, 0.35)
    assert d  # al círculo, sin paso de tiempo cero de por medio
    assert abs(pos[0] - 0.35 / math.sqrt(2)) < 1e-9
    # La reflexión circular v' = v - 2(v.n)n son ~10 operaciones
    # float, así que (a, a) solo se alcanza a 1e-12, no bit a bit
    # (el rebote en pared sí es negación exacta, arriba).
    assert abs(vel[0] - a) < 1e-12 and abs(vel[1] - a) < 1e-12


def test_m_igual_uno_y_delta_cero():
    """M = 1 reproduce el caso sin acoplamiento (1404/702).
    delta = 0 con M = 8: las 8 trayectorias son idénticas, así
    que la corrida es exactamente 8 copias de M = 1: emitidos y
    cancelaciones se multiplican por 8 y R sigue siendo 0.5. El
    pool sigue funcionando porque los vectores emitidos en
    vueltas posteriores se oponen a los de vueltas anteriores
    (el pool no es solo la vuelta actual)."""
    ref = correr_superposicion(n=20000, base=0.4321, m=1, delta=0.0)
    assert ref["emitidos"] == 1404 and ref["cancelaciones"] == 702
    assert ref["R"] == 0.5
    s = correr_superposicion(n=20000, base=0.4321, m=8, delta=0.0)
    assert s["emitidos"] == 8 * ref["emitidos"]
    assert s["cancelaciones"] == 8 * ref["cancelaciones"]
    assert s["R"] == 0.5
    assert s["pool_final"] == 0


# (e) Reversibilidad ------------------------------------------------------

def _rev_pre(n, angulo):
    """n choques hacia adelante desde un estado PRE-colisión
    (sobre la pared x = 1, velocidad hacia dentro: ese es el
    estado justo antes de un choque, así que el último paso
    inverso termina exactamente en él) y n hacia atrás con la
    velocidad invertida. Devuelve (err_pos, err_vel)."""
    p0 = np.array([1.0, 0.2])
    v0 = np.array([math.cos(angulo), math.sin(angulo)])
    pos, vel = p0.copy(), v0.copy()
    for _ in range(n):
        pos, vel, _ = paso(pos, vel, 0.35)
    vel = -vel
    for _ in range(n):
        pos, vel, _ = paso(pos, vel, 0.35)
    return float(np.linalg.norm(pos - p0)), float(np.linalg.norm(vel + v0))


def test_paso_es_involucion_un_paso():
    """Un paso hacia adelante y uno hacia atrás con la velocidad
    invertida devuelve al estado inicial. Dos casos: pared
    (pre-colisión en (1, 0.2)) y círculo (pre-colisión: punto
    sobre el círculo + velocidad entrante). Medido: pared
    err_pos 5.6e-17, err_vel 0.0; círculo err_pos 1.0e-15,
    err_vel 5.5e-15. La tolerancia 1e-12 cubre O(10) operaciones
    float (~2e-15) con 1000x de margen."""
    p0 = np.array([1.0, 0.2])
    v0 = np.array([math.cos(0.4321), math.sin(0.4321)])
    p1, v1, _ = paso(p0, v0, 0.35)
    p2, v2, _ = paso(p1, -v1, 0.35)
    assert np.linalg.norm(p2 - p0) < 1e-12
    assert np.linalg.norm(v2 + v0) < 1e-12
    pos = np.array([-0.7, 0.2])
    vel = np.array([math.cos(0.4321), math.sin(0.4321)])
    pre = None
    for _ in range(20):
        pb, vb = pos.copy(), vel.copy()
        pos, vel, d = paso(pos, vel, 0.35)
        if d:
            pre = (pos.copy(), vb.copy())
            break
    assert pre is not None
    p1, v1, _ = paso(pre[0], pre[1], 0.35)
    p2, v2, _ = paso(p1, -v1, 0.35)
    assert np.linalg.norm(p2 - pre[0]) < 1e-12
    assert np.linalg.norm(v2 + pre[1]) < 1e-12


def test_reversibilidad_n_pequeno():
    """n = 5, 10, 20: la vuelta vuelve al estado inicial con
    error < 100 * e^{lambda*n} * eps (lambda = 0.75/choque,
    eps = 2.2e-16). Cada choque amplifica el redondeo por
    e^lambda ~ 2.1; el cociente medido error/(e^{lambda*n}*eps)
    es <= 0.95, así que C = 100 tiene 100x de margen. Las
    corridas incluyen choques con el dispersor (1, 2 y 4 en
    0.4321), así que se prueban los dos tipos de rebote."""
    for ang in [0.4321, 1.1234]:
        for n in [5, 10, 20]:
            ep, ev = _rev_pre(n, ang)
            cota = 100 * math.exp(LAM * n) * EPS
            assert ep < cota, (ang, n, ep, cota)
            assert ev < cota, (ang, n, ev, cota)


def test_reversibilidad_n_grande_no_vuelve():
    """n = 1000: la vuelta NO vuelve, y eso es el caos, no un bug.
    e^{0.75*1000} * eps ~ 10^308 >> tamaño de la caja (2.8): el
    redondeo inicial ya está saturado. La saturación llega antes:
    e^{0.75*50} * eps ~ 3.8 > 2.8, así que a n = 50 el error ya
    es O(1) (medido 1.58). El test de n pequeño prueba que el
    paso es una involución exacta; este test solo documenta que
    a n grande el error satura. La cota 1e-3 es deliberadamente
    floja: el error saturado es un número aleatorio O(1)
    (medido 1.02 a n = 1000), y P(< 1e-3) ~ 1e-6."""
    ep, ev = _rev_pre(1000, 0.4321)
    assert ep > 1e-3, ep
    assert ev > 1e-3, ev


if __name__ == "__main__":
    test_energia_rapidez_uno_en_cada_choque()
    test_rebote_pared_conserva_rapidez_y_una_componente()
    test_rebote_circulo_conserva_rapidez_e_invierte_la_normal()
    test_paso_no_modifica_sus_argumentos()
    test_sin_penetracion_del_dispersor()
    test_rasante_sobre_el_circulo_no_entra()
    test_r_cero_sin_dispersor()
    test_pi_cuarto_regular()
    test_angulo_cero_recta()
    test_angulo_pi_medio_recta()
    test_n_igual_uno()
    test_esquina_invierte_las_dos_componentes()
    test_m_igual_uno_y_delta_cero()
    test_paso_es_involucion_un_paso()
    test_reversibilidad_n_pequeno()
    test_reversibilidad_n_grande_no_vuelve()
    print("16/16 pruebas del simulador pasaron")
