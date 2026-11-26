"""Qué detecciones de YOLO se usan como semillas: la regla de x y el control de vecinas."""
import numpy as np

from src.hibrido import parametros as P
from src.hibrido.seguimiento import Seguidor


def filtrar_por_x(candidatas, fps):
    """Saca las candidatas cuya x está lejos de la de las candidatas de alrededor.

    En un video lateral con el dron quieto el yugo sube y baja sobre una línea vertical, así que una detección muy
    corrida en x es otra cosa. `candidatas` es {cuadro: (cx, cy, w, h)}. Se descarta la que está a más de
    TOLERANCIA_X_CAJAS anchos de caja de la mediana de x de las candidatas de los VENTANA_X_S segundos de alrededor.
    Con menos de MINIMO_SEMILLAS candidatas no se descarta ninguna.
    """
    if len(candidatas) < P.MINIMO_SEMILLAS:
        return dict(candidatas)
    cuadros = np.array(sorted(candidatas))
    xs = np.array([candidatas[k][0] for k in cuadros])
    anchos = np.array([candidatas[k][2] for k in cuadros])
    medio = P.VENTANA_X_S * fps / 2
    quedan = {}
    for k, x in zip(cuadros, xs):
        cerca = np.abs(cuadros - k) <= medio
        if abs(x - np.median(xs[cerca])) <= P.TOLERANCIA_X_CAJAS * np.median(anchos[cerca]):
            quedan[int(k)] = candidatas[int(k)]
    return quedan


def _llega(cuadros, desde, hasta):
    """Si siguiendo la plantilla de `desde` por esos cuadros se termina sobre la caja `hasta`."""
    seguidor, punto = Seguidor(cuadros[0], desde), None
    for cuadro in cuadros[1:]:
        punto = seguidor.paso(cuadro)
        if punto is None:
            return False
    return (punto is not None and punto[2] >= P.PUNTAJE_MINIMO
            and np.hypot(punto[0] - hasta[0], punto[1] - hasta[1]) < P.TOLERANCIA_CAJAS * hasta[3])


def se_enlazan(cuadros, a, b):
    """Si dos semillas seguidas se confirman entre sí.

    Siguiendo la plantilla de `a` hacia adelante se tiene que llegar a la caja `b`, y siguiendo la de `b` hacia atrás,
    a la caja `a`. `cuadros` va del cuadro de `a` al de `b`, los dos incluidos.
    """
    return len(cuadros) > 1 and _llega(cuadros, a, b) and _llega(cuadros[::-1], b, a)
