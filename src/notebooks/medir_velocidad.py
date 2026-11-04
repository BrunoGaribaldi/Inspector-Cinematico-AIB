"""Mide cuanto tarda el detector en cada cuadro de un video, separando las etapas.

    python -m src.notebooks.medir_velocidad --pesos models/corridas/yolo26m_1536_b6/weights/best.pt --imgsz 1536 \
        --video VIDEO_4K.mp4 --video VIDEO_1080p.mp4 > docs/medidas/velocidad.csv

Para cada video y cada precision procesa CUADROS cuadros seguidos, de a uno como llegan del video. Antes pasa
CALENTAR cuadros que no se cuentan, porque las primeras pasadas son mas lentas. Deja una fila por cuadro: leer el
cuadro del video, las tres etapas que mide Ultralytics (preparar la imagen, la red y armar las cajas) y el tiempo de
toda la llamada a predict.

- Con --dispositivo cpu mide en el procesador, y solo en fp32, porque en la CPU no se usa media precision.
- Con un modelo exportado a TensorRT (.engine) mide solo fp16, que es como se exporto. El imgsz tiene que ser el
  del archivo, por ejemplo --imgsz 864 1536.
- --sin-encabezado sirve para agregar filas a un archivo que ya tiene el encabezado.

Corre en el entorno de requirements-entrenamiento.txt.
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
COLUMNAS = ["dispositivo", "formato", "hilos", "video", "resolucion", "precision", "cuadro",
            "leer_ms", "preparar_ms", "red_ms", "cajas_ms", "predict_ms", "memoria_gb"]


def nombre_dispositivo(dispositivo):
    if dispositivo != "cpu":
        return torch.cuda.get_device_name(int(dispositivo))
    for linea in Path("/proc/cpuinfo").read_text().splitlines():
        if linea.startswith("model name"):
            return linea.split(":", 1)[1].strip()
    return "cpu"


def medir(modelo, video, imgsz, conf, media_precision, dispositivo, memoria_de_torch):
    if memoria_de_torch:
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
        r = modelo.predict(cuadro, imgsz=imgsz, conf=conf, half=media_precision, device=dispositivo, verbose=False)[0]
        total = time.perf_counter() - inicio
        if i >= CALENTAR:
            filas.append({"cuadro": i, "leer_ms": 1000 * leer, "preparar_ms": r.speed["preprocess"], "red_ms": r.speed["inference"],
                          "cajas_ms": r.speed["postprocess"], "predict_ms": 1000 * total,
                          "resolucion": f"{cuadro.shape[1]}x{cuadro.shape[0]}"})
    cap.release()
    # La memoria de torch no ve la que reserva TensorRT, y en la CPU no aplica: en esos casos queda vacia
    memoria = torch.cuda.max_memory_reserved() / 1024**3 if memoria_de_torch else float("nan")
    return [{**f, "memoria_gb": memoria} for f in filas]


def main():
    parser = argparse.ArgumentParser(description="Mide el tiempo por cuadro del detector sobre videos.")
    parser.add_argument("--pesos", required=True)
    parser.add_argument("--imgsz", type=int, nargs="+", required=True, help="un lado, o alto y ancho para un .engine")
    parser.add_argument("--conf", type=float, default=0.75)
    parser.add_argument("--video", action="append", required=True)
    parser.add_argument("--dispositivo", default="0", help="numero de GPU o cpu")
    parser.add_argument("--sin-encabezado", action="store_true")
    args = parser.parse_args()

    tensorrt = Path(args.pesos).suffix == ".engine"
    if args.dispositivo == "cpu":
        precisiones = [("fp32", False)]
    elif tensorrt:
        precisiones = [("fp16", True)]
    else:
        precisiones = [("fp32", False), ("fp16", True)]
    imgsz = args.imgsz[0] if len(args.imgsz) == 1 else args.imgsz
    comunes = {"dispositivo": nombre_dispositivo(args.dispositivo), "formato": "TensorRT" if tensorrt else "PyTorch",
               "hilos": torch.get_num_threads() if args.dispositivo == "cpu" else ""}

    escritor = csv.DictWriter(sys.stdout, fieldnames=COLUMNAS)
    if not args.sin_encabezado:
        escritor.writeheader()
    for video in args.video:
        for precision, media in precisiones:
            modelo = YOLO(args.pesos, task="detect")  # uno nuevo por combinacion, para que fp16 no quede de la pasada anterior
            filas = medir(modelo, video, imgsz, args.conf, media, args.dispositivo,
                          memoria_de_torch=args.dispositivo != "cpu" and not tensorrt)
            for f in filas:
                escritor.writerow({k: round(v, 2) if isinstance(v, float) else v
                                   for k, v in {**f, **comunes, "video": Path(video).name, "precision": precision}.items()})
            del modelo
            if args.dispositivo != "cpu":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
