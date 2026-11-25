"""Recorre un video y anota dónde está el yugo en cada cuadro procesado."""
import subprocess
from functools import lru_cache

import cv2
import numpy as np

from src.predecir import IMGSZ, PESOS, UMBRAL, cajas_a_dict

PASO = 3  # 1 de cada 3 cuadros: unos 10 por segundo a 30 fps
ANCHO_IMAGEN = 1920
ANCHO_FONDO = 960  # para medir el movimiento de la cámara alcanza con la imagen achicada
ANCHO_VIDEO = 1280
COLOR_CAJA = (61, 179, 242)


@lru_cache(maxsize=1)
def cargar_modelo():
    from ultralytics import YOLO
    return YOLO(str(PESOS))


def _abrir(video):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not fps > 0:
        cap.release()
        raise ValueError("No se puede leer el video")
    return cap, fps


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


def _anotar(cuadro, cajas):
    """El cuadro achicado y con las detecciones dibujadas."""
    factor = min(1.0, ANCHO_VIDEO / cuadro.shape[1])
    ancho, alto = (int(lado * factor) // 2 * 2 for lado in (cuadro.shape[1], cuadro.shape[0]))  # H.264 pide pares
    chico = cv2.resize(cuadro, (ancho, alto), interpolation=cv2.INTER_AREA)
    for c in cajas:
        x1, y1, x2, y2 = (int(c[k] * factor) for k in ("x1", "y1", "x2", "y2"))
        cv2.rectangle(chico, (x1, y1), (x2, y2), COLOR_CAJA, 2)
        cv2.putText(chico, f"yugo {c['confianza']:.2f}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, COLOR_CAJA, 2, cv2.LINE_AA)
    return chico


def leer_posiciones(video, modelo, umbral=UMBRAL, paso=PASO, progreso=None, destino=None):
    """Por cada cuadro procesado: tiempo, y alto de la caja más confiable (NaN si no hubo) y
    desplazamiento vertical acumulado del fondo. Con `destino`, además guarda ahí esos cuadros
    como video, con las cajas dibujadas."""
    cap, fps = _abrir(video)
    codificador = None
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    filas, cajas = [], {}
    anterior, camara, yugo = None, 0.0, []
    i = 0
    while cap.grab():
        if i % paso == 0:
            ok, cuadro = cap.retrieve()
            if not ok:
                break
            [r] = modelo.predict(cuadro, imgsz=IMGSZ, conf=umbral, verbose=False)
            alto_img, ancho_img = cuadro.shape[:2]
            detectadas = cajas_a_dict(video, ancho_img, alto_img,
                                      r.boxes.xyxy.tolist(), r.boxes.conf.tolist())["cajas"]
            factor = ANCHO_FONDO / ancho_img
            fondo = cv2.cvtColor(cv2.resize(cuadro, None, fx=factor, fy=factor), cv2.COLOR_BGR2GRAY)
            if anterior is not None:
                camara += _desplazamiento_vertical(anterior, fondo, yugo) / factor
            anterior = fondo
            yugo = [[c[k] * factor for k in ("x1", "y1", "x2", "y2")] for c in detectadas[:1]]
            if detectadas:
                c = cajas[i] = detectadas[0]
                filas.append((i / fps, (c["y1"] + c["y2"]) / 2, c["y2"] - c["y1"], camara))
            else:
                filas.append((i / fps, np.nan, np.nan, camara))
            if destino:
                anotado = _anotar(cuadro, detectadas)
                if codificador is None:
                    codificador = _codificador(destino, anotado.shape[1], anotado.shape[0], fps / paso)
                codificador.stdin.write(anotado.tobytes())
            if progreso and total > 0:
                progreso(min(1.0, (i + 1) / total))
        i += 1
    cap.release()
    if codificador:
        codificador.stdin.close()
        if codificador.wait() != 0:
            raise OSError(f"ffmpeg no pudo guardar {destino}")
    if not filas:
        raise ValueError("El video no tiene cuadros")
    t, y, alto, camara_y = np.array(filas).T
    return {"t": t, "y": y, "alto": alto, "camara_y": camara_y, "cajas": cajas, "fps": fps,
            "duracion_s": i / fps}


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
                      COLOR_CAJA, grosor)
    cv2.line(cuadro, (0, int(y)), (cuadro.shape[1], int(y)), (47, 50, 215), grosor)
    if cuadro.shape[1] > ANCHO_IMAGEN:
        factor = ANCHO_IMAGEN / cuadro.shape[1]
        cuadro = cv2.resize(cuadro, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(destino), cuadro):
        raise OSError(f"No se pudo guardar {destino}")
