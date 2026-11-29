"""YOLO de la versión 3, el modelo final (07_modelo_nuevo.ipynb), para buscar las semillas.

Ultralytics se importa recién al crear el detector, así el resto del paquete y sus tests corren sin Ultralytics ni
GPU. Corre en el entorno del worker (requirements-entrenamiento.txt).
"""
import hashlib

from src.hibrido import parametros as P
from src.predecir import IMGSZ, PESOS


def _sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


class DetectorYolo:
    """Usa la GPU con fp16 si hay una, y si no, la CPU. Con dispositivo="cpu" usa la CPU aunque haya GPU."""

    def __init__(self, pesos=PESOS, imgsz=IMGSZ, dispositivo=None):
        import torch
        from ultralytics import YOLO
        self.modelo = YOLO(str(pesos))
        self.imgsz = imgsz
        self.gpu = dispositivo != "cpu" and torch.cuda.is_available()
        self.dispositivo = 0 if self.gpu else "cpu"
        self.descripcion = {"pesos": str(pesos), "sha256": _sha256(pesos), "imgsz": imgsz, "gpu": self.gpu}

    def mejor_caja(self, cuadro):
        """Confianza y caja (cx, cy, w, h en píxeles) de la detección más confiable, o (0, None) si no hay ninguna."""
        [r] = self.modelo.predict(cuadro, imgsz=self.imgsz, conf=P.CONF_MINIMA_YOLO, half=self.gpu, verbose=False,
                                  max_det=5, device=self.dispositivo)
        if not len(r.boxes):
            return 0.0, None
        k = int(r.boxes.conf.argmax())
        return float(r.boxes.conf[k]), tuple(float(v) for v in r.boxes.xywh[k].tolist())
