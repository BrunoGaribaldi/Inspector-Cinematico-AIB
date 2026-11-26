"""Seguimiento del yugo con matchTemplate entre dos detecciones de YOLO."""
import cv2
import numpy as np

from src.hibrido import parametros as P


def _subpixel(r, x, y):
    """Afina la posición del máximo de matchTemplate con una parábola en cada eje."""
    def corrimiento(antes, centro, despues):
        curvatura = antes - 2 * centro + despues
        return 0.0 if curvatura == 0 else float(np.clip(0.5 * (antes - despues) / curvatura, -0.5, 0.5))

    dx = corrimiento(r[y, x - 1], r[y, x], r[y, x + 1]) if 0 < x < r.shape[1] - 1 else 0.0
    dy = corrimiento(r[y - 1, x], r[y, x], r[y + 1, x]) if 0 < y < r.shape[0] - 1 else 0.0
    return x + dx, y + dy


class Seguidor:
    """Sigue el recorte de una semilla cuadro por cuadro, en el orden en que se le pasan los cuadros.

    En cada cuadro busca solo alrededor de donde debería estar el yugo según la velocidad que traía. Si el parecido
    no llega a PUNTAJE_MINIMO, no corrige la velocidad y sigue avanzando con la última. Cuando la zona de búsqueda se
    sale de la imagen queda perdido y ya no devuelve nada.
    """

    def __init__(self, cuadro, caja):
        cx, cy, w, h = caja
        w, h = int(round(w)), int(round(h))
        x0, y0 = max(0, int(round(cx - w / 2))), max(0, int(round(cy - h / 2)))
        self.plantilla = cuadro[y0:y0 + h, x0:x0 + w]
        self.perdido = min(self.plantilla.shape) < P.LADO_MINIMO
        self.dx, self.dy = cx - x0, cy - y0  # del borde superior izquierdo del recorte al centro de la caja
        self.x, self.y = float(x0), float(y0)
        self.vx = self.vy = 0.0

    def paso(self, cuadro):
        """(cx, cy, puntaje) en el cuadro que se le pasa, o None si la búsqueda se salió de la imagen."""
        if self.perdido:
            return None
        alto, ancho = self.plantilla.shape
        gx, gy = int(round(self.x + self.vx)), int(round(self.y + self.vy))
        x0, y0 = max(0, gx - P.MARGEN_X), max(0, gy - P.MARGEN_Y)
        x1 = min(cuadro.shape[1], gx + ancho + P.MARGEN_X)
        y1 = min(cuadro.shape[0], gy + alto + P.MARGEN_Y)
        if x1 - x0 < ancho or y1 - y0 < alto:  # sin esto, un límite negativo haría buscar en el otro lado del cuadro
            self.perdido = True
            return None
        r = cv2.matchTemplate(cuadro[y0:y1, x0:x1], self.plantilla, cv2.TM_CCOEFF_NORMED)
        _, puntaje, _, (mx, my) = cv2.minMaxLoc(r)
        if not np.isfinite(puntaje):  # una zona o una plantilla sin textura
            puntaje = 0.0
        sx, sy = _subpixel(r, mx, my)
        nx, ny = x0 + sx, y0 + sy
        if puntaje >= P.PUNTAJE_MINIMO:
            self.vx, self.vy = 0.5 * self.vx + 0.5 * (nx - self.x), 0.5 * self.vy + 0.5 * (ny - self.y)
            self.x, self.y = nx, ny
        else:
            self.x, self.y = self.x + self.vx, self.y + self.vy
        return nx + self.dx, ny + self.dy, float(puntaje)


def combinar(adelante, alto_adelante, atras, alto_atras):
    """Estado de un cuadro a partir de lo que encontraron la búsqueda hacia adelante y la búsqueda hacia atrás.

    Cada búsqueda es (cx, cy, puntaje), o None si no llegó a ese cuadro, y cada alto es el de la caja de la semilla de
    donde salió. Devuelve (estado, motivo, cx, cy, puntaje, cual), donde `cual` dice qué búsqueda dio la posición
    ("adelante" o "atras"). Si no hay detección, cx, cy y cual son None.
    """
    opciones = [(p, alto, cual) for p, alto, cual in
                ((adelante, alto_adelante, "adelante"), (atras, alto_atras, "atras")) if p is not None]
    if not opciones:
        return "sin_deteccion", "borde", None, None, None, None
    (cx, cy, puntaje), alto, cual = max(opciones, key=lambda o: o[0][2])
    if puntaje < P.PUNTAJE_MINIMO:
        return "sin_deteccion", "puntaje_bajo", None, None, puntaje, None
    if len(opciones) == 2 and np.hypot(adelante[0] - atras[0], adelante[1] - atras[1]) > P.TOLERANCIA_CAJAS * alto:
        return "sin_deteccion", "no_coinciden", None, None, puntaje, None
    return "plantilla", None, cx, cy, puntaje, cual
