"""Propaga cajas anotadas a mano a las demas fotos de una toma, buscando el yugo con plantillas de OpenCV.

Una toma se representa con un DataFrame con una fila por foto y las columnas fase, ruta, ancho, alto y caja.
En las semillas, caja es un dict con x, y, width y height en % de la foto (esquina superior izquierda);
en las demas fotos, None.
"""
import cv2
import numpy as np

ESCALA = 0.5  # las fotos se trabajan a 1920 de ancho, sea cual sea su resolucion
PLANTILLAS = 5  # se prueban las semillas mas cercanas en fase
VENTANA = (1.5, 2.5)  # cuanto se busca alrededor del recorrido, en anchos y altos de caja
ALTO_ANCHA = 4.0
PUNTAJE_ANCHA = 0.85  # debajo de este puntaje se busca en todo el ancho, por si la camara salto
MEJORA_ANCHA = 0.05  # la busqueda ancha se acepta solo si mejora al menos esto
PUNTAJE_DUDOSO = 0.8  # debajo de este puntaje se compara la caja con sus vecinas firmes
PUNTAJE_FIRME = 0.85
ALEJADA = 0.8  # distancia a las vecinas firmes, en tamanos de caja, a partir de la que se vuelve a buscar
VENTANA_VECINAS = (0.7, 0.7)


def a_pixeles(caja, ancho, alto):
    """Pasa una caja en % a x1, y1, x2, y2 en pixeles."""
    return np.array([caja["x"] * ancho / 100, caja["y"] * alto / 100,
                     (caja["x"] + caja["width"]) * ancho / 100, (caja["y"] + caja["height"]) * alto / 100])


def a_porcentaje(b, ancho, alto):
    x1, x2 = np.clip(b[[0, 2]], 0, ancho)
    y1, y2 = np.clip(b[[1, 3]], 0, alto)
    return {"x": float(100 * x1 / ancho), "y": float(100 * y1 / alto),
            "width": float(100 * (x2 - x1) / ancho), "height": float(100 * (y2 - y1) / alto)}


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    interseccion = w * h
    return interseccion / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - interseccion)


def leer_fotos(toma):
    """Lee las fotos en gris a la resolucion de trabajo. Devuelve id -> (imagen, factor)."""
    fotos = {}
    for o in toma.itertuples():
        f = ESCALA * 3840 / o.ancho
        gris = cv2.imread(str(o.ruta), cv2.IMREAD_GRAYSCALE)
        fotos[o.Index] = (cv2.resize(gris, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), f)
    return fotos


def _caja_trabajo(o, fotos):
    return a_pixeles(o.caja, o.ancho, o.alto) * fotos[o.Index][1]


def _centro(b):
    return b[[0, 2]].mean(), b[[1, 3]].mean()


def _recorrido(o, semillas, fotos):
    """Centro y tamano esperados de la caja en la fase de la foto, interpolando entre semillas."""
    orden = sorted(semillas, key=lambda s: s.fase)
    fases = [s.fase for s in orden]
    cajas = np.array([_caja_trabajo(s, fotos) for s in orden])
    return (np.interp(o.fase, fases, cajas[:, [0, 2]].mean(1)), np.interp(o.fase, fases, cajas[:, [1, 3]].mean(1)),
            np.interp(o.fase, fases, cajas[:, 2] - cajas[:, 0]), np.interp(o.fase, fases, cajas[:, 3] - cajas[:, 1]))


def _buscar(o, semillas, fotos, cx, cy, ancho_ventana, alto_ventana):
    """Mejor coincidencia entre las semillas cercanas. Sin ancho_ventana mira todo el ancho de la foto."""
    g = fotos[o.Index][0]
    mejor = None
    for s in sorted(semillas, key=lambda s: abs(s.fase - o.fase))[:PLANTILLAS]:
        b = _caja_trabajo(s, fotos)
        w, h = b[2] - b[0], b[3] - b[1]
        x1, y1 = int(max(0, b[0])), int(max(0, b[1]))
        plantilla = fotos[s.Index][0][y1:int(b[3]), x1:int(b[2])]
        X1, X2 = 0, g.shape[1]
        if ancho_ventana is not None:
            X1, X2 = int(max(0, cx - ancho_ventana * w - w / 2)), int(min(g.shape[1], cx + ancho_ventana * w + w / 2))
        Y1, Y2 = int(max(0, cy - alto_ventana * h - h / 2)), int(min(g.shape[0], cy + alto_ventana * h + h / 2))
        ventana = g[Y1:Y2, X1:X2]
        if ventana.shape[0] <= plantilla.shape[0] or ventana.shape[1] <= plantilla.shape[1]:
            continue
        _, puntaje, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(ventana, plantilla, cv2.TM_CCOEFF_NORMED))
        if mejor is None or puntaje > mejor[1]:
            izquierda, arriba = x + X1 + b[0] - x1, y + Y1 + b[1] - y1
            mejor = (np.array([izquierda, arriba, izquierda + w, arriba + h]), float(puntaje))
    return mejor


def _con_tamano(b, w, h):
    cx, cy = _centro(b)
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def predecir(o, semillas, fotos):
    """Caja de una foto a partir de las semillas. Devuelve la caja en pixeles de trabajo, el puntaje y el metodo."""
    cx, cy, w, h = _recorrido(o, semillas, fotos)
    caja, puntaje, metodo = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]), 0.0, "normal"
    cerca = _buscar(o, semillas, fotos, cx, cy, *VENTANA)
    if cerca is not None:
        caja, puntaje = cerca
    if puntaje < PUNTAJE_ANCHA:
        ancha = _buscar(o, semillas, fotos, cx, cy, None, ALTO_ANCHA)
        if ancha is not None and ancha[1] > puntaje + MEJORA_ANCHA:
            caja, puntaje = ancha
            metodo = "ancha"
    return _con_tamano(caja, w, h), puntaje, metodo


def propagar_toma(toma, fotos):
    """Caja de cada foto sin semilla. Devuelve id -> dict con caja (en %), puntaje y metodo."""
    filas = list(toma.sort_values("fase").itertuples())
    semillas = [o for o in filas if isinstance(o.caja, dict)]
    resultado = {}
    for o in filas:
        if not isinstance(o.caja, dict):
            resultado[o.Index] = predecir(o, semillas, fotos)
    firmes = [(o.fase, _caja_trabajo(o, fotos) if isinstance(o.caja, dict) else resultado[o.Index][0]) for o in filas
              if isinstance(o.caja, dict) or resultado[o.Index][1] >= PUNTAJE_FIRME]
    fases = [f for f, _ in firmes]

    # una caja dudosa que se aleja de sus vecinas firmes se vuelve a buscar cerca de ellas
    for o in filas:
        if isinstance(o.caja, dict) or resultado[o.Index][1] >= PUNTAJE_DUDOSO or len(firmes) < 2:
            continue
        b = resultado[o.Index][0]
        cx = np.interp(o.fase, fases, [_centro(c)[0] for _, c in firmes])
        cy = np.interp(o.fase, fases, [_centro(c)[1] for _, c in firmes])
        if abs(_centro(b)[1] - cy) > ALEJADA * (b[3] - b[1]) or abs(_centro(b)[0] - cx) > ALEJADA * (b[2] - b[0]):
            cerca = _buscar(o, semillas, fotos, cx, cy, *VENTANA_VECINAS)
            if cerca is not None:
                _, _, w, h = _recorrido(o, semillas, fotos)
                resultado[o.Index] = (_con_tamano(cerca[0], w, h), cerca[1], "vecinas")

    salida = {}
    for o in filas:
        if not isinstance(o.caja, dict):
            b, puntaje, metodo = resultado[o.Index]
            salida[o.Index] = {"caja": a_porcentaje(b / fotos[o.Index][1], o.ancho, o.alto), "puntaje": puntaje, "metodo": metodo}
    return salida


def ocultar_semillas(toma, fotos):
    """Control sin revision: oculta cada semilla y la predice desde las demas. Devuelve id -> (IoU, puntaje, metodo)."""
    semillas = [o for o in toma.itertuples() if isinstance(o.caja, dict)]
    control = {}
    for s in semillas:
        b, puntaje, metodo = predecir(s, [q for q in semillas if q.Index != s.Index], fotos)
        control[s.Index] = (float(iou(b, _caja_trabajo(s, fotos))), puntaje, metodo)
    return control


def simular_semillas(toma, fotos, n):
    """Con una toma anotada entera: deja n semillas parejas y mide el IoU de las demas fotos. Devuelve id -> IoU."""
    g = toma.sort_values("fase")
    elegidas = set(g.index[np.unique(np.round(np.linspace(0, len(g) - 1, n)).astype(int))])
    filas = list(g.itertuples())
    semillas = [o for o in filas if o.Index in elegidas]
    return {o.Index: float(iou(predecir(o, semillas, fotos)[0], _caja_trabajo(o, fotos)))
            for o in filas if o.Index not in elegidas}
