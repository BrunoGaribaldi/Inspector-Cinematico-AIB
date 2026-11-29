"""Las dos lecturas del video: primero YOLO busca las semillas y después la plantilla sigue el yugo entre ellas."""
import copy
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.hibrido import parametros as P
from src.hibrido.seguimiento import Seguidor, combinar
from src.hibrido.semillas import filtrar_por_x, se_enlazan

COLUMNAS = ["cuadro", "t", "estado", "motivo", "x", "y", "w", "h", "yolo_conf", "plantilla_puntaje"]
PARTE_PRIMERA_LECTURA = 0.6  # del avance informado: con YOLO, la primera lectura es la más lenta


def _abrir(video):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not fps > 0:
        cap.release()
        raise ValueError("No se puede leer el video")
    return cap, fps


class _Tabla:
    """Una fila por cuadro. Arranca toda sin detección, con motivo sin_semillas."""

    def __init__(self, n, fps, confianza):
        self.n, self.fps = n, fps
        self.estado = np.full(n, "sin_deteccion", dtype=object)
        self.motivo = np.full(n, "sin_semillas", dtype=object)
        self.caja = np.full((n, 4), np.nan)
        self.puntaje = np.full(n, np.nan)
        self.conf = np.full(n, np.nan)
        for i, c in confianza.items():
            if i < n:
                self.conf[i] = c

    def poner(self, i, estado, motivo=None, caja=None, puntaje=None):
        self.estado[i], self.motivo[i] = estado, motivo
        self.caja[i] = caja if caja is not None else np.nan
        self.puntaje[i] = puntaje if puntaje is not None else np.nan

    def como_tabla(self):
        x, y, w, h = np.round(self.caja, 2).T
        return pd.DataFrame({
            "cuadro": np.arange(self.n), "t": np.round(np.arange(self.n) / self.fps, 4),
            "estado": self.estado, "motivo": self.motivo, "x": x, "y": y, "w": w, "h": h,
            "yolo_conf": np.round(self.conf, 4), "plantilla_puntaje": np.round(self.puntaje, 4),
        })[COLUMNAS]


def _primera_lectura(video, detector, umbral, informar):
    """YOLO en 1 de cada PASO_YOLO cuadros.

    Devuelve la confianza de cada cuadro donde corrió, las candidatas a semilla ({cuadro: (cx, cy, w, h)} con
    confianza >= umbral), la cantidad de cuadros, los fps y el tamaño de la imagen.
    """
    cap, fps = _abrir(video)
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    confianza, candidatas = {}, {}
    i = ancho = alto = 0
    try:
        while cap.grab():
            if i % P.PASO_YOLO == 0:
                ok, cuadro = cap.retrieve()
                if not ok:
                    break
                alto, ancho = cuadro.shape[:2]
                conf, caja = detector.mejor_caja(cuadro)
                confianza[i] = conf if conf >= P.CONF_MINIMA_YOLO else 0.0
                if caja is not None and conf >= umbral:
                    candidatas[i] = caja
            i += 1
            if total > 0:
                informar(i / total)
    finally:
        cap.release()
    if i == 0:
        raise ValueError("El video no tiene cuadros")
    return confianza, candidatas, i, fps, ancho, alto


def _franja(semillas, ancho):
    """Columnas de la imagen que se guardan en la segunda lectura: las de las semillas más MARGEN_FRANJA."""
    izquierda = min(cx - w / 2 for cx, _, w, _ in semillas.values())
    derecha = max(cx + w / 2 for cx, _, w, _ in semillas.values())
    return max(0, int(izquierda) - P.MARGEN_FRANJA), min(ancho, int(np.ceil(derecha)) + P.MARGEN_FRANJA)


class _SegundaLectura:
    """Recibe la franja de cada cuadro en orden y resuelve cada tramo apenas se sabe que la semilla que lo cierra vale.

    Una semilla vale si se enlaza con la anterior o con la siguiente (control de vecinas). Con menos de
    MINIMO_SEMILLAS valen todas. Cada semilla se confirma apenas se puede, así la búsqueda hacia adelante arranca
    enseguida. Se guardan las franjas desde la última semilla válida, hasta MAXIMO_TRAMO_S segundos. Las que se
    descartan por memoria antes pasan por la búsqueda hacia adelante, así que solo pierden la de hacia atrás. Por lo
    mismo, dos semillas separadas por más de MAXIMO_TRAMO_S no pueden confirmarse entre sí.
    """

    def __init__(self, tabla, semillas, x0, fps):
        self.tabla, self.x0 = tabla, x0
        self.sem = {k: (cx - x0, cy, w, h) for k, (cx, cy, w, h) in semillas.items()}
        self.orden = sorted(self.sem)
        self.vecinas = len(self.orden) >= P.MINIMO_SEMILLAS
        self.maximo = max(2, int(P.MAXIMO_TRAMO_S * fps))
        self.franjas = {}  # cuadro: franja en gris, del más viejo al más nuevo y sin saltos
        self.inicial = {}  # cuadro de una candidata: su seguidor sin usar
        self.alcanzadas = 0
        self.ultima = None  # última semilla válida, con todo lo anterior ya resuelto
        self.adelante, self.hacia_adelante, self.alimentado = None, {}, None
        self.validas = 0

    def cuadro(self, i, franja):
        self.franjas[i] = franja
        if i in self.sem:
            self.inicial[i] = Seguidor(franja, self.sem[i])
        self._limitar_memoria()
        if self.alcanzadas < len(self.orden) and i == self.orden[self.alcanzadas]:
            j = self.alcanzadas
            self.alcanzadas += 1
            if not self.vecinas:
                self._cerrar(i)
            elif j and self._enlazan(self.orden[j - 1], i):
                # Se confirman entre sí: valen las dos. La anterior puede estar cerrada desde su propia vecina.
                if self.ultima != self.orden[j - 1]:
                    self._cerrar(self.orden[j - 1])
                self._cerrar(i)

    def terminar(self, n):
        if self.ultima is not None:
            self._alimentar(n - 1)
            for k in range(self.ultima + 1, n):
                self._resolver(k, self.hacia_adelante.get(k), self.ultima, None, None)

    def _enlazan(self, a, b):
        if a not in self.franjas:  # el tramo era más largo que lo que entra en memoria
            return False
        return se_enlazan([self.franjas[k] for k in range(a, b + 1)], self.sem[a], self.sem[b])

    def _cerrar(self, v):
        """Resuelve los cuadros entre la última semilla válida y `v`, que acaba de resultar válida."""
        desde = 0 if self.ultima is None else self.ultima + 1
        if self.ultima is not None:
            self._alimentar(v - 1)
        hacia_atras, seguidor = {}, copy.copy(self.inicial[v])
        for k in range(v - 1, desde - 1, -1):
            if k not in self.franjas:
                break
            punto = seguidor.paso(self.franjas[k])
            if punto is None:
                break
            hacia_atras[k] = punto
        for k in range(desde, v):
            if self.ultima is None and k not in hacia_atras and k not in self.franjas:
                continue  # antes de la primera semilla y fuera de memoria: queda sin_semillas
            self._resolver(k, self.hacia_adelante.get(k), self.ultima, hacia_atras.get(k), v)
        cx, cy, w, h = self.sem[v]
        self.tabla.poner(v, "yolo", caja=(cx + self.x0, cy, w, h))
        self.validas += 1
        self.ultima, self.adelante, self.hacia_adelante, self.alimentado = v, copy.copy(self.inicial[v]), {}, v
        for k in [k for k in self.franjas if k < v]:
            del self.franjas[k]
        for k in [k for k in self.inicial if k < v]:
            del self.inicial[k]

    def _alimentar(self, hasta):
        """Avanza la búsqueda hacia adelante desde la última semilla válida hasta el cuadro `hasta`."""
        for k in range(self.alimentado + 1, hasta + 1):
            if k not in self.franjas:
                break
            punto = self.adelante.paso(self.franjas[k])
            if punto is not None:
                self.hacia_adelante[k] = punto
            self.alimentado = k

    def _limitar_memoria(self):
        while len(self.franjas) > self.maximo:
            viejo = next(iter(self.franjas))
            if self.ultima is not None and viejo > self.alimentado:
                self._alimentar(viejo)
            del self.franjas[viejo]

    def _resolver(self, k, adelante, desde, atras, hasta):
        alto = lambda s: self.sem[s][3] if s is not None else None
        estado, motivo, cx, cy, puntaje, cual = combinar(adelante, alto(desde), atras, alto(hasta))
        if cx is None:
            self.tabla.poner(k, estado, motivo, puntaje=puntaje)
        else:
            _, _, w, h = self.sem[desde if cual == "adelante" else hasta]
            self.tabla.poner(k, estado, caja=(cx + self.x0, cy, w, h), puntaje=puntaje)


def _segunda_lectura(video, tabla, semillas, x0, x1, fps, n, informar):
    cap, _ = _abrir(video)
    lectura = _SegundaLectura(tabla, semillas, x0, fps)
    i = 0
    try:
        while i < n:
            ok, cuadro = cap.read()
            if not ok:
                break
            lectura.cuadro(i, cv2.cvtColor(cuadro[:, x0:x1], cv2.COLOR_BGR2GRAY))
            i += 1
            informar(i / n)
    finally:
        cap.release()
    lectura.terminar(i)
    return lectura.validas


def detectar(video, progreso=None, umbral=P.UMBRAL_SEMILLA, detector=None):
    """Detecta el yugo en todos los cuadros de un video lateral.

    Devuelve (tabla, datos). La tabla tiene una fila por cuadro con las columnas de COLUMNAS. `estado` es "yolo",
    "plantilla" o "sin_deteccion". `motivo` dice por qué no hubo detección: "puntaje_bajo", "no_coinciden", "borde"
    o "sin_semillas". x, y, w y h son la caja en píxeles y solo están si hubo detección, nunca se interpolan.
    `yolo_conf` queda vacío donde YOLO no corrió y es 0 donde corrió sin ver nada. `datos` resume el video, el modelo
    y los parámetros.

    `progreso`, si se pasa, recibe el avance de 0 a 1. `detector` es para usar otro modelo o uno falso en los tests,
    y tiene que tener `mejor_caja(cuadro)` y `descripcion`. Lanza ValueError si el video no se puede leer. Un video
    donde YOLO no encuentra el yugo no es un error: todas sus filas quedan con motivo sin_semillas.
    """
    inicio = time.perf_counter()
    if detector is None:
        from src.hibrido.yolo import DetectorYolo
        detector = DetectorYolo()

    def parte(desde, peso):
        return lambda f: progreso(min(1.0, desde + peso * f)) if progreso else None

    confianza, candidatas, n, fps, ancho, alto = _primera_lectura(video, detector, umbral,
                                                                 parte(0, PARTE_PRIMERA_LECTURA))
    semillas = filtrar_por_x(candidatas, fps)
    tabla = _Tabla(n, fps, confianza)
    franja, validas = None, 0
    if semillas:
        franja = _franja(semillas, ancho)
        validas = _segunda_lectura(video, tabla, semillas, *franja, fps, n,
                                   parte(PARTE_PRIMERA_LECTURA, 1 - PARTE_PRIMERA_LECTURA))
    if progreso:
        progreso(1.0)
    datos = {
        "video": str(Path(video)), "fps": fps, "ancho": ancho, "alto": alto, "cuadros": n,
        "modelo": getattr(detector, "descripcion", None), "umbral_semilla": umbral, "parametros": P.como_dict(),
        "franja_x": list(franja) if franja else None,
        "semillas": {"candidatas": len(candidatas), "tras_regla_x": len(semillas), "validas": validas},
        "segundos": round(time.perf_counter() - inicio, 2),
    }
    return tabla.como_tabla(), datos
