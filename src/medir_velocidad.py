"""Mide cuanto tarda el detector en cada cuadro de un video, separando las etapas.

    python -m src.medir_velocidad --pesos models/corridas/yolo26m_1536_b6/weights/best.pt --imgsz 1536 \
        --video VIDEO_4K.mp4 --video VIDEO_1080p.mp4 > docs/medidas/velocidad_rtx3070ti.csv

Para cada video y cada precision (fp32 y fp16) procesa CUADROS cuadros seguidos, de a uno como llegan del video.
Antes pasa CALENTAR cuadros que no se cuentan, porque las primeras pasadas por la GPU son mas lentas.
Deja una fila por cuadro: leer el cuadro del video, las tres etapas que mide Ultralytics (preparar la imagen,
la red y armar las cajas) y el tiempo de toda la llamada a predict. Corre en el entorno de requirements-entrenamiento.txt.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

CALENTAR = 20
CUADROS = 300
COLUMNAS = ["gpu", "video", "resolucion", "precision", "cuadro", "leer_ms", "preparar_ms", "red_ms", "cajas_ms", "predict_ms", "memoria_gb"]


def medir(modelo, video, imgsz, conf, media_precision):
    torch.cuda.reset_peak_memory_stats()
    cap = cv2.VideoCapture(str(video))
    filas = []
    for i in range(CALENTAR + CUADROS):
        inicio = time.perf_counter()
        ok, cuadro = cap.read()
        leer = time.perf_counter() - inicio
        if not ok:
            break
        inicio = time.perf_counter()
        r = modelo.predict(cuadro, imgsz=imgsz, conf=conf, half=media_precision, verbose=False)[0]
        total = time.perf_counter() - inicio
        if i >= CALENTAR:
            filas.append({"cuadro": i, "leer_ms": 1000 * leer, "preparar_ms": r.speed["preprocess"], "red_ms": r.speed["inference"],
                          "cajas_ms": r.speed["postprocess"], "predict_ms": 1000 * total,
                          "resolucion": f"{cuadro.shape[1]}x{cuadro.shape[0]}"})
    cap.release()
    memoria = torch.cuda.max_memory_reserved() / 1024**3
    return [{**f, "memoria_gb": memoria} for f in filas]


def main():
    parser = argparse.ArgumentParser(description="Mide el tiempo por cuadro del detector sobre videos.")
    parser.add_argument("--pesos", required=True)
    parser.add_argument("--imgsz", type=int, required=True)
    parser.add_argument("--conf", type=float, default=0.75)
    parser.add_argument("--video", action="append", required=True)
    args = parser.parse_args()
    gpu = torch.cuda.get_device_name()
    escritor = csv.DictWriter(sys.stdout, fieldnames=COLUMNAS)
    escritor.writeheader()
    for video in args.video:
        for precision, media in [("fp32", False), ("fp16", True)]:
            modelo = YOLO(args.pesos)  # uno nuevo por combinacion, para que fp16 no quede de la pasada anterior
            for f in medir(modelo, video, args.imgsz, args.conf, media):
                escritor.writerow({k: round(v, 2) if isinstance(v, float) else v
                                   for k, v in {**f, "gpu": gpu, "video": Path(video).name, "precision": precision}.items()})
            del modelo
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
