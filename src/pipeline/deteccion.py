"""Recorre un video y anota dónde está el yugo en cada cuadro.

La detección es la del híbrido (src/hibrido, 08_hibrido.ipynb): YOLO busca el yugo en 1 de cada 5 cuadros y
matchTemplate lo sigue en los demás, así que hay una posición por cuadro. Después una tercera lectura del video mide
cuánto se movió la cámara y arma el video con las cajas dibujadas. Al final se afina la posición para poder calcular la
aceleración (posicion.py).
"""
import logging
import subprocess
from functools import lru_cache

import cv2
import numpy as np

from src.hibrido import detectar
from src.hibrido import parametros as P
from src.pipeline import posicion

PASO_CAMARA = 3  # la cámara se mide en 1 de cada 3 cuadros y en el resto se interpola
ANCHO_IMAGEN = 1920
ANCHO_FONDO = 960  # para medir el movimiento de la cámara alcanza con la imagen achicada
ANCHO_VIDEO = 1280
COLOR = {"yolo": (61, 179, 242), "plantilla": (230, 140, 40)}  # naranja si la encontró YOLO, azul si la plantilla
NOMBRE = {"yolo": "YOLO", "plantilla": "plantilla"}
PARTE_HIBRIDO = 0.5  # del avance informado: el híbrido lee el video dos veces y corre YOLO
PARTE_CAMARA = 0.2  # la tercera lectura. Lo que queda es de la posición fina
log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def cargar_modelo():
    from src.hibrido.yolo import DetectorYolo
    return DetectorYolo()


def _abrir(video):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not fps > 0:
        cap.release()
        raise ValueError("No se puede leer el video")
    return cap, fps


def _parte(progreso, desde, peso):
    """El avance de una etapa, de 0 a 1, llevado al tramo que le toca del avance total."""
    return (lambda f: progreso(min(1.0, desde + peso * f))) if progreso else None


def _cajas(tabla):
    """{cuadro: caja} de los cuadros con detección. La caja va por sus esquinas, con la confianza de YOLO o el
    puntaje de la plantilla según quién la encontró."""
    con = tabla[tabla["estado"] != "sin_deteccion"]
    confianza = con["yolo_conf"].where(con["estado"] == "yolo", con["plantilla_puntaje"])
    return {int(r.cuadro): {"x1": float(r.x - r.w / 2), "y1": float(r.y - r.h / 2), "x2": float(r.x + r.w / 2),
                            "y2": float(r.y + r.h / 2), "confianza": float(c), "estado": r.estado}
            for r, c in zip(con.itertuples(), confianza)}


def _desplazamiento_vertical(anterior, actual, sin_mirar):
    """Cuánto se movió el fondo entre dos cuadros. La mediana ignora lo que se mueve en el equipo,
    y las cajas del yugo (x1, y1, x2, y2) se excluyen."""
    mascara = np.full(anterior.shape, 255, np.uint8)
    for x1, y1, x2, y2 in sin_mirar:
        margen = int(y2 - y1) // 2 + 2
        mascara[max(0, int(y1) - margen):int(y2) + margen, max(0, int(x1) - margen):int(x2) + margen] = 0
    puntos = cv2.goodFeaturesToTrack(anterior, maxCorners=300, qualityLevel=0.01, minDistance=15, mask=mascara)
    if puntos is None:
        return 0.0
    nuevos, seguido, _ = cv2.calcOpticalFlowPyrLK(anterior, actual, puntos, None)
    movidos = (nuevos - puntos)[seguido.ravel() == 1]
    return float(np.median(movidos[:, 0, 1])) if len(movidos) else 0.0


def _codificador(destino, ancho, alto, fps):
    """ffmpeg que recibe cuadros crudos y escribe un H.264, que cualquier navegador reproduce."""
    return subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ancho}x{alto}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(destino)],
        stdin=subprocess.PIPE)


def _anotar(cuadro, caja):
    """El cuadro achicado y con la caja del yugo, si hubo, en el color de quien la encontró."""
    factor = min(1.0, ANCHO_VIDEO / cuadro.shape[1])
    ancho, alto = (int(lado * factor) // 2 * 2 for lado in (cuadro.shape[1], cuadro.shape[0]))  # H.264 pide pares
    chico = cv2.resize(cuadro, (ancho, alto), interpolation=cv2.INTER_AREA)
    if caja:
        color = COLOR[caja["estado"]]
        x1, y1, x2, y2 = (int(caja[k] * factor) for k in ("x1", "y1", "x2", "y2"))
        cv2.rectangle(chico, (x1, y1), (x2, y2), color, 2)
        texto = f"{NOMBRE[caja['estado']]} {caja['confianza']:.2f}".replace(".", ",")
        cv2.putText(chico, texto, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return chico


def _tercera_lectura(video, n, fps, cajas, destino, informar):
    """Mide la cámara en 1 de cada PASO_CAMARA cuadros y, con `destino`, guarda el video anotado con todos los
    cuadros. Devuelve el desplazamiento vertical acumulado del fondo en cada cuadro."""
    cap, _ = _abrir(video)
    codificador = None
    medidos, camara = [], []
    anterior, acumulado, yugo = None, 0.0, []
    i = 0
    while i < n and cap.grab():
        mide = i % PASO_CAMARA == 0
        if mide or destino:
            ok, cuadro = cap.retrieve()
            if not ok:
                break
        if mide:
            factor = ANCHO_FONDO / cuadro.shape[1]
            fondo = cv2.cvtColor(cv2.resize(cuadro, None, fx=factor, fy=factor), cv2.COLOR_BGR2GRAY)
            if anterior is not None:
                acumulado += _desplazamiento_vertical(anterior, fondo, yugo) / factor
            anterior = fondo
            # la caja que se tapa es la del cuadro anterior, que es donde se buscan los puntos del fondo
            caja = cajas.get(i)
            yugo = [[caja[k] * factor for k in ("x1", "y1", "x2", "y2")]] if caja else []
            medidos.append(i)
            camara.append(acumulado)
        if destino:
            anotado = _anotar(cuadro, cajas.get(i))
            if codificador is None:
                codificador = _codificador(destino, anotado.shape[1], anotado.shape[0], fps)
            codificador.stdin.write(anotado.tobytes())
        if informar:
            informar((i + 1) / n)
        i += 1
    cap.release()
    if codificador:
        codificador.stdin.close()
        if codificador.wait() != 0:
            raise OSError(f"ffmpeg no pudo guardar {destino}")
    return np.interp(np.arange(n), medidos, camara)


def _posicion_fina(video, tabla, camara_y, progreso):
    """(altura afinada en cada cuadro, cómo se midió o por qué no). Es un agregado y nunca hace fallar la inspección:
    si no se puede medir, la altura queda toda en NaN."""
    try:
        y, _, datos = posicion.medir(video, tabla, camara_y, progreso)
        return y, datos
    except posicion.NoSePuede as e:
        motivo = str(e)
    except Exception:
        log.exception("No se pudo afinar la posición")
        motivo = "error interno"
    return np.full(len(tabla), np.nan), {"metodo": None, "motivo": motivo}


def leer_posiciones(video, detector, umbral=P.UMBRAL_SEMILLA, progreso=None, destino=None):
    """Una fila por cuadro: tiempo, y y alto de la caja del yugo (NaN si no hubo), desplazamiento vertical acumulado
    del fondo, y la y afinada y sin el movimiento de la cámara (`y_fina`), con cómo se midió en `posicion`. Con
    `destino`, además guarda ahí el video con las cajas dibujadas.

    `detector` es el de cargar_modelo(), o uno falso en los tests, con `mejor_caja(cuadro)`. `umbral` es la
    confianza mínima de YOLO para que una detección sea semilla del híbrido. También devuelve la tabla del híbrido,
    con una columna más para la cámara y otra para la posición fina.
    """
    tabla, datos = detectar(video, _parte(progreso, 0, PARTE_HIBRIDO), umbral, detector)
    n, fps = datos["cuadros"], datos["fps"]
    if not n:
        raise ValueError("El video no tiene cuadros")
    cajas = _cajas(tabla)
    camara_y = _tercera_lectura(video, n, fps, cajas, destino, _parte(progreso, PARTE_HIBRIDO, PARTE_CAMARA))
    listo = PARTE_HIBRIDO + PARTE_CAMARA
    y_fina, como = _posicion_fina(video, tabla, camara_y, _parte(progreso, listo, 1 - listo))
    if progreso:
        progreso(1.0)
    tabla["camara_y"], tabla["y_fina"] = np.round(camara_y, 2), np.round(y_fina, 3)
    return {"t": tabla["t"].to_numpy(float), "y": tabla["y"].to_numpy(float), "alto": tabla["h"].to_numpy(float),
            "camara_y": camara_y, "y_fina": y_fina, "posicion": como, "cajas": cajas, "fps": fps, "duracion_s": n / fps,
            "tabla": tabla}


def guardar_cuadro(video, indice, y, caja, destino):
    """Guarda un cuadro con la caja del yugo y una línea horizontal a la altura y."""
    cap, _ = _abrir(video)
    # Se avanza cuadro a cuadro porque saltar a un índice no es exacto en HEVC
    for _ in range(indice + 1):
        if not cap.grab():
            cap.release()
            raise ValueError(f"El video no tiene el cuadro {indice}")
    _, cuadro = cap.retrieve()
    cap.release()
    grosor = max(2, cuadro.shape[1] // 800)
    if caja:
        cv2.rectangle(cuadro, (int(caja["x1"]), int(caja["y1"])), (int(caja["x2"]), int(caja["y2"])),
                      COLOR[caja["estado"]], grosor)
    cv2.line(cuadro, (0, int(y)), (cuadro.shape[1], int(y)), (47, 50, 215), grosor)
    if cuadro.shape[1] > ANCHO_IMAGEN:
        factor = ANCHO_IMAGEN / cuadro.shape[1]
        cuadro = cv2.resize(cuadro, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(destino), cuadro):
        raise OSError(f"No se pudo guardar {destino}")
