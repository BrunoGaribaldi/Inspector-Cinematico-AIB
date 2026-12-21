"""Afina la posición del yugo que dio el híbrido, para poder calcular la aceleración (09_sistema.ipynb, sección 3).

El híbrido encuentra el yugo en cada cuadro con un error de 1 o 2 píxeles. Para los golpes por minuto y la carrera
alcanza, pero la aceleración sale de derivar dos veces y agranda mucho dos cosas:

- los saltos entre semillas. La plantilla hereda el corrimiento de la caja de YOLO de donde salió, y YOLO nunca marca dos
  veces exactamente el mismo lugar, así que la posición salta un poco cada 5 cuadros.
- la cámara. Lo que sube o baja el dron queda sumado al movimiento del yugo.

Acá se vuelve a leer el video y se corrigen las dos, usando al híbrido solo para saber dónde mirar. El yugo se compara
siempre con los mismos 7 recortes del video, así que no hay saltos, y la cámara se mide con puntos quietos cerca del pozo,
comparados siempre con el primer cuadro para que el error no se acumule.

Es un agregado. Si algo no se puede medir se dice por qué y la inspección sale igual. Tampoco se interpola: un cuadro que el
híbrido no vio, o donde los recortes no se reconocen, queda vacío. Los límites van en anchos de caja y no en píxeles, para que
sirvan igual en 4K y en 1080p.
"""
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

# Recortes de referencia
ALTURAS = (0.03, 0.15, 0.325, 0.5, 0.675, 0.85, 0.97)  # en qué parte del recorrido se busca cada uno
CONF_REFERENCIA = 0.7      # confianza mínima de YOLO en ese cuadro
CERCANOS = 12              # entre las 12 detecciones de YOLO más cercanas a esa altura se elige la de mayor confianza
MEDIO_ANCHO = 0.42         # el recorte va del centro hasta acá, en anchos y altos de caja: sin el borde, donde
MEDIO_ALTO = 0.45          # se ve el fondo
MIN_REFERENCIAS = 3        # con menos recortes no se intenta
MIN_COMUNES = 20           # cuadros donde se tienen que reconocer dos recortes para saber cuánto difieren

# Cómo se ubica cada recorte
MARGEN_PX = 24             # se busca a esta distancia de donde dice el híbrido
PARECIDO_MINIMO = 0.45     # de matchTemplate
DESACUERDO_PX = 1.6        # entre matchTemplate y el ajuste fino: si difieren más, el ajuste se fue a otro lado
SUELTO_PX = 4              # un recorte que en un cuadro queda más lejos que esto de los demás no se usa ahí
MIN_POR_CUADRO = 2         # con uno solo no hay con qué controlarlo
MIN_COBERTURA = 0.9        # de los cuadros que vio el híbrido; con menos se usa la posición del híbrido
DISPERSION_MAXIMA = 0.02   # desacuerdo típico entre recortes, en anchos de caja (en los videos que medimos, menos de 0,01)

# Puntos quietos (las distancias, en anchos de caja)
MAX_PUNTOS = 420
SEPARACION = 0.45
COLUMNA_DEL_YUGO = 2.2     # a cada lado: ahí se mueven el yugo, el vástago y las riendas
BORDE = 0.4                # arriba y abajo de la imagen
PRESENCIA = 0.95           # se usan los puntos que se siguieron en casi todo el video…
VAIVEN = 0.025             # …y que se mueven con el resto: desvío máximo contra la mediana (al menos 1 px)
CERCA = 9                  # a cada lado del pozo
MIN_PUNTOS = 6

RECORRIDO_MINIMO = 0.5     # en altos de caja, igual que metricas.AMPLITUD_MINIMA: con menos, el equipo está detenido
LIMITE_S = 300             # si tarda más que esto se abandona: el aviso de la cola vuelve a los 10 minutos
HILOS = 4                  # ubicar los recortes de un cuadro lleva unos 4 ms: más hilos solo se estorban con el decodificador


class NoSePuede(Exception):
    """No se pudo afinar la posición. El mensaje dice por qué."""


def _mediana_por_fila(a):
    """np.nanmedian(a, 1) sin protestar por las filas vacías: quedan en NaN."""
    hay = np.isfinite(a).any(1)
    mediana = np.full(len(a), np.nan)
    if hay.any():
        mediana[hay] = np.nanmedian(a[hay], 1)
    return mediana


class _Yugo:
    """Los recortes de referencia y cómo se busca cada uno en un cuadro."""

    def __init__(self, tabla):
        y, w, h = (tabla[c].to_numpy(dtype=float) for c in ("y", "w", "h"))
        self.visto = np.isfinite(y)
        self.x, self.y = tabla["x"].to_numpy(dtype=float), y
        self.ancho, self.alto = float(np.nanmedian(w)), float(np.nanmedian(h))
        self.arriba, self.abajo = (float(v) for v in np.percentile(y[self.visto], [1, 99]))
        self.columna = float(np.median(self.x[self.visto]))
        self.w, self.h = int(self.ancho * MEDIO_ANCHO), int(self.alto * MEDIO_ALTO)
        self.recortes = {}

    @property
    def recorrido(self):
        return self.abajo - self.arriba

    def elegir(self, conf, ancho_video, alto_video):
        """Los cuadros de donde se toman los recortes: uno por altura, donde YOLO estuvo más seguro."""
        entero = self.visto & (np.nan_to_num(self.x) - self.w >= 0) & (np.nan_to_num(self.x) + self.w < ancho_video)
        entero &= (np.nan_to_num(self.y) - self.h >= 0) & (np.nan_to_num(self.y) + self.h < alto_video)
        candidatos = np.flatnonzero(entero & (np.nan_to_num(conf) > CONF_REFERENCIA))
        elegidos = set()
        for altura in ALTURAS if len(candidatos) else ():
            distancia = np.abs(self.y[candidatos] - (self.arriba + altura * self.recorrido))
            cercanos = candidatos[np.argsort(distancia, kind="stable")[:CERCANOS]]
            elegidos.add(int(cercanos[np.argmax(conf[cercanos])]))
        return sorted(elegidos)

    def recortar(self, i, gris):
        cx, cy = int(round(self.x[i])), int(round(self.y[i]))
        self.recortes[i] = gris[cy - self.h:cy + self.h + 1, cx - self.w:cx + self.w + 1].astype(np.float32)

    def ubicar(self, i, gris):
        """(la altura del yugo en el cuadro i según cada recorte, cuánto se parece cada uno). NaN donde no se reconoce."""
        alturas, parecidos = np.full((2, len(self.recortes)), np.nan)
        if not self.visto[i]:
            return alturas, parecidos
        x0 = max(0, int(round(self.x[i])) - self.w - MARGEN_PX)
        y0 = max(0, int(round(self.y[i])) - self.h - MARGEN_PX)
        x1, y1 = int(round(self.x[i])) + self.w + MARGEN_PX + 1, int(round(self.y[i])) + self.h + MARGEN_PX + 1
        zona = gris[y0:y1, x0:x1].astype(np.float32)
        for k, recorte in enumerate(self.recortes.values()):
            if zona.shape[0] < recorte.shape[0] + 4 or zona.shape[1] < recorte.shape[1] + 4:
                continue
            _, parecido, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(zona, recorte, cv2.TM_CCOEFF_NORMED))
            if not parecido >= PARECIDO_MINIMO:
                continue
            try:
                _, ajuste = cv2.findTransformECC(
                    recorte, zona, np.array([[1, 0, dx], [0, 1, dy]], np.float32), cv2.MOTION_TRANSLATION,
                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-5), None, 5)
            except cv2.error:  # no convergió
                continue
            if abs(ajuste[1, 2] - dy) < DESACUERDO_PX:
                alturas[k], parecidos[k] = y0 + ajuste[1, 2] + self.h, parecido
        return alturas, parecidos


def _corrimientos(alturas):
    """
    Cada recorte se tomó donde estaba el centro de SU caja, que nunca cae dos veces en el mismo lugar: trae un corrimiento
    fijo respecto de los demás. Sale de lo que difieren de a dos en los cuadros donde se reconocen los dos (mínimos
    cuadrados). NaN en los que no se pueden enlazar con el resto.
    """
    k = alturas.shape[1]
    filas, diferencias, enlazados = [], [], np.eye(k, dtype=bool)
    for a in range(k):
        for b in range(a + 1, k):
            resta = alturas[:, a] - alturas[:, b]
            resta = resta[np.isfinite(resta)]
            if len(resta) < MIN_COMUNES:
                continue
            peso, fila = np.sqrt(len(resta)), np.zeros(k)
            fila[a], fila[b] = peso, -peso
            filas.append(fila)
            diferencias.append(peso * np.median(resta))
            enlazados[a, b] = enlazados[b, a] = True
    for _ in range(k):  # quién llega a quién, pasando por otros
        enlazados = (enlazados.astype(int) @ enlazados.astype(int)) > 0
    grupo = enlazados[np.argmax(enlazados.sum(1))]
    if not filas or grupo.sum() < MIN_REFERENCIAS:
        return np.full(k, np.nan)
    filas.append(np.ones(k))  # el corrimiento común a todos es arbitrario: suman cero
    diferencias.append(0.0)
    corrimiento = np.linalg.lstsq(np.array(filas), np.array(diferencias), rcond=None)[0]
    return np.where(grupo, corrimiento, np.nan)


def _combinar(alturas, parecidos):
    """
    (posición, desacuerdo) en cada cuadro. Por la perspectiva, un recorte se reconoce bien cerca de la altura donde se
    tomó y cada vez menos al alejarse: cada uno pesa según cuánto se parece, así a lo largo de la carrera unos relevan a
    otros de a poco. Con la mediana, cada vez que uno dejaba de reconocerse la posición daba un saltito.
    """
    alturas = alturas - _corrimientos(alturas)
    suelto = np.abs(alturas - _mediana_por_fila(alturas)[:, None]) > SUELTO_PX
    alturas = np.where(suelto, np.nan, alturas)
    hay = np.isfinite(alturas)
    alturas[hay.sum(1) < MIN_POR_CUADRO] = np.nan
    hay = np.isfinite(alturas)
    peso = np.where(hay, (parecidos - PARECIDO_MINIMO + 0.01) ** 2, 0.0)
    total = peso.sum(1)
    total[total == 0] = np.nan
    y = np.where(hay, alturas, 0)
    media = (peso * y).sum(1) / total
    return media, np.sqrt((peso * (y - media[:, None]) ** 2).sum(1) / total)


class _Camara:
    """Puntos quietos del primer cuadro, seguidos en los demás."""

    CRITERIO = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.003)

    def __init__(self, primero, yugo, n):
        self.primero, self.yugo = primero, yugo
        alto, ancho = primero.shape
        donde = np.full((alto, ancho), 255, np.uint8)
        margen, borde = int(COLUMNA_DEL_YUGO * yugo.ancho), int(BORDE * yugo.ancho)
        donde[:, max(0, int(yugo.columna) - margen):int(yugo.columna) + margen] = 0
        donde[:borde], donde[alto - borde:] = 0, 0
        puntos = cv2.goodFeaturesToTrack(primero, MAX_PUNTOS, 0.01, max(10, SEPARACION * yugo.ancho), mask=donde,
                                         blockSize=9)
        self.puntos = puntos if puntos is not None else np.empty((0, 1, 2), np.float32)
        self.ultimo = self.puntos.copy()
        self.movido = np.full((n, len(self.puntos)), np.nan, np.float32)

    def cuadro(self, i, gris):
        if not len(self.puntos):
            return
        nuevos, seguido, _ = cv2.calcOpticalFlowPyrLK(
            self.primero, gris, self.puntos, self.ultimo.copy(), winSize=(31, 31), maxLevel=2,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW, criteria=self.CRITERIO)
        ok = seguido.ravel() == 1
        self.movido[i, ok] = (nuevos - self.puntos)[ok, 0, 1]
        self.ultimo[ok] = nuevos[ok]

    def resultado(self):
        """(movimiento vertical desde el primer cuadro, de dónde salió, cuántos puntos). None si no hay puntos quietos."""
        quietos = np.isfinite(self.movido).mean(0) > PRESENCIA if len(self.puntos) else np.zeros(0, bool)
        if quietos.sum() < MIN_PUNTOS:
            return None, None, int(quietos.sum())
        resto = self.movido - _mediana_por_fila(self.movido[:, quietos])[:, None]
        vaiven = np.full(len(self.puntos), np.inf)
        vaiven[quietos] = np.nanstd(resto[:, quietos], 0)
        quietos &= vaiven < max(1.0, VAIVEN * self.yugo.ancho)
        x, y = self.puntos[:, 0, 0], self.puntos[:, 0, 1]
        # al costado de la mitad de abajo del recorrido: a la distancia del yugo, no la del fondo
        cerca = quietos & (y > self.yugo.abajo - 0.25 * self.yugo.recorrido)
        cerca &= np.abs(x - self.yugo.columna) < CERCA * self.yugo.ancho
        for cuales, nombre in ((cerca, "pozo"), (quietos, "fondo")):
            if cuales.sum() >= MIN_PUNTOS:
                # un cuadro donde se perdieron todos queda sin cámara, y entonces sin posición
                return _mediana_por_fila(self.movido[:, cuales]), nombre, int(cuales.sum())
        return None, None, int(quietos.sum())


def _abrir(video):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise NoSePuede("no se pudo volver a abrir el video")
    return cap


def _primer_cuadro_y_recortes(video, yugo, cuadros):
    """Lee hasta el último cuadro de referencia: se queda con el primer cuadro y saca los recortes."""
    cap = _abrir(video)
    primero = None
    try:
        for i in range(max(cuadros, default=0) + 1):
            if not cap.grab():
                break
            if i and i not in cuadros:
                continue
            ok, cuadro = cap.retrieve()
            if not ok:
                break
            gris = cv2.cvtColor(cuadro, cv2.COLOR_BGR2GRAY)
            primero = gris if primero is None else primero
            if i in cuadros:
                yugo.recortar(i, gris)
    finally:
        cap.release()
    if primero is None:
        raise NoSePuede("no se pudo leer el primer cuadro")
    return primero


def _recorrer(video, yugo, camara, n, limite, progreso):
    """Una lectura del video entero: la cámara va en orden en un hilo, y el yugo de cada cuadro en los demás."""
    alturas, parecidos = np.full((2, n, len(yugo.recortes)), np.nan)
    hilos = max(1, min(HILOS, (os.cpu_count() or 2) - 1))
    cap = _abrir(video)
    try:
        with ThreadPoolExecutor(1) as de_la_camara, ThreadPoolExecutor(hilos) as del_yugo:
            esperando = deque()

            def recoger():
                i, posicion, movimiento = esperando.popleft()
                alturas[i], parecidos[i] = posicion.result()
                movimiento.result()

            for i in range(n):
                ok, cuadro = cap.read()
                if not ok:
                    break
                if time.perf_counter() > limite:
                    raise NoSePuede("tardaba demasiado")
                gris = cv2.cvtColor(cuadro, cv2.COLOR_BGR2GRAY)
                esperando.append((i, del_yugo.submit(yugo.ubicar, i, gris), de_la_camara.submit(camara.cuadro, i, gris)))
                if len(esperando) > 2 * hilos:  # los cuadros 4K que están en memoria tienen un tope
                    recoger()
                if progreso:
                    progreso((i + 1) / n)
            while esperando:
                recoger()
    finally:
        cap.release()
    return alturas, parecidos


def medir(video, tabla, camara_de_respaldo=None, progreso=None, limite_s=LIMITE_S):
    """
    Afina la posición que dio el híbrido.

    Args:
        video: ruta al video.
        tabla: la del híbrido, una fila por cuadro (x, y, w, h, yolo_conf).
        camara_de_respaldo: movimiento vertical de la cámara por cuadro, para cuando no hay puntos quietos.
        progreso: si se pasa, recibe el avance de 0 a 1.

    Returns:
        (y, camara, datos). `y` es la altura del yugo con el movimiento de la cámara ya restado, en píxeles del video
        y como se vería desde el primer cuadro; NaN donde no hay medición. `camara` es lo que se restó. `datos` dice
        cómo se midió: metodo ("recortes" o, si no se reconocen, "detector"), camara ("pozo", "fondo" o "respaldo"),
        referencias, puntos, cobertura_pct, desacuerdo_px y segundos.

    Raises:
        NoSePuede: con el motivo. La inspección sigue sin esto.
    """
    inicio = time.perf_counter()
    n = len(tabla)
    if not tabla["y"].notna().any():
        raise NoSePuede("no se detectó el yugo")
    yugo = _Yugo(tabla)
    if yugo.recorrido < RECORRIDO_MINIMO * yugo.alto:
        raise NoSePuede("el equipo está detenido")

    cap = _abrir(video)
    ancho_video, alto_video = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    cuadros = yugo.elegir(tabla["yolo_conf"].to_numpy(dtype=float), ancho_video, alto_video)
    primero = _primer_cuadro_y_recortes(video, yugo, cuadros)
    camara = _Camara(primero, yugo, n)
    alturas, parecidos = _recorrer(video, yugo, camara, n, inicio + limite_s, progreso)

    y, desacuerdo = (_combinar(alturas, parecidos) if len(yugo.recortes) >= MIN_REFERENCIAS
                     else (np.full(n, np.nan),) * 2)
    cobertura = float(np.isfinite(y).sum() / yugo.visto.sum())
    tipico = float(np.nanmedian(desacuerdo)) if cobertura else None
    metodo = "recortes"
    if cobertura < MIN_COBERTURA or tipico > DISPERSION_MAXIMA * yugo.ancho:
        metodo, y = "detector", yugo.y.copy()

    movimiento, de_donde, puntos = camara.resultado()
    if movimiento is None:
        if camara_de_respaldo is None or len(camara_de_respaldo) != n:
            raise NoSePuede("no hay puntos quietos para medir la cámara")
        movimiento, de_donde = np.asarray(camara_de_respaldo, dtype=float), "respaldo"

    return y - movimiento, movimiento, {
        "metodo": metodo, "camara": de_donde, "referencias": [int(i) for i in yugo.recortes], "puntos": puntos,
        "cobertura_pct": round(100 * cobertura, 1), "desacuerdo_px": None if tipico is None else round(tipico, 2),
        "camara_px": round(float(np.nanmax(movimiento) - np.nanmin(movimiento)), 1), "segundos": round(time.perf_counter() - inicio, 1),
    }
