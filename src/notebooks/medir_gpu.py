"""Mide memoria de GPU y tiempo de un paso de entrenamiento para cada modelo, imgsz y batch.

Usa datos sinteticos, asi que no hace falta el dataset. Se corre en el servidor de entrenamiento y deja
una fila por combinacion en la salida estandar:

    python src/notebooks/medir_gpu.py --tope-gb 6 | grep -E '^(modelo|yolo26)' > docs/medidas/gpu_rtx3090.csv

El tope evita ocupar la memoria que usan otros procesos si la GPU esta compartida. Una combinacion que no
entra en el tope se anota con oom=1, y las de batch mas grande de ese modelo e imgsz no se prueban.
"""
import argparse
import copy
import gc
import time

import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

MODELOS = ["yolo26s", "yolo26m", "yolo26l", "yolo26x"]
IMGSZ = [640, 960, 1280, 1536, 1920]
BATCHES = [1, 2, 4, 8, 16]
PASOS = 4


def _lote(batch, imgsz, dispositivo):
    return {
        "img": torch.rand(batch, 3, imgsz, imgsz, device=dispositivo),
        "cls": torch.zeros(batch, 1, device=dispositivo),
        "bboxes": torch.tensor([[0.5, 0.5, 0.02, 0.04]], device=dispositivo).repeat(batch, 1),
        "batch_idx": torch.arange(batch, device=dispositivo, dtype=torch.float32),
    }


def medir_entrenamiento(modelo, imgsz, batch, dispositivo):
    """Memoria maxima (GB) y segundos por paso, con AMP y una copia del modelo como la EMA del entrenamiento."""
    torch.cuda.reset_peak_memory_stats(dispositivo)
    red = YOLO(f"{modelo}.yaml").model.to(dispositivo).train()
    red.args = get_cfg()
    ema = copy.deepcopy(red).eval()
    optimizador = torch.optim.AdamW(red.parameters(), lr=1e-3)
    escalador = torch.amp.GradScaler("cuda")
    tiempos = []
    for _ in range(PASOS):
        inicio = time.perf_counter()
        with torch.amp.autocast("cuda"):
            perdida, _ = red(_lote(batch, imgsz, dispositivo))
        escalador.scale(perdida.sum()).backward()
        escalador.step(optimizador)
        escalador.update()
        optimizador.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        tiempos.append(time.perf_counter() - inicio)
    memoria = torch.cuda.max_memory_reserved(dispositivo) / 1024**3
    del red, ema, optimizador, escalador
    return memoria, min(tiempos[1:])


def medir_inferencia(modelo, imgsz, dispositivo):
    """Milisegundos por foto, de a una, con media precision."""
    red = YOLO(f"{modelo}.yaml").model.to(dispositivo).eval().half()
    x = torch.rand(1, 3, imgsz, imgsz, device=dispositivo).half()
    tiempos = []
    with torch.inference_mode():
        for _ in range(12):
            inicio = time.perf_counter()
            red(x)
            torch.cuda.synchronize()
            tiempos.append(time.perf_counter() - inicio)
    del red
    return 1000 * sorted(tiempos[2:])[len(tiempos[2:]) // 2]


def _limpiar():
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tope-gb", type=float, default=6)
    args = parser.parse_args()
    dispositivo = torch.device("cuda:0")
    total = torch.cuda.get_device_properties(dispositivo).total_memory / 1024**3
    torch.cuda.set_per_process_memory_fraction(args.tope_gb / total, dispositivo)
    print("modelo,imgsz,batch,memoria_gb,segundos_por_paso,oom,inferencia_ms", flush=True)
    for modelo in MODELOS:
        for imgsz in IMGSZ:
            inferencia = ""
            try:
                inferencia = round(medir_inferencia(modelo, imgsz, dispositivo), 1)
            except torch.cuda.OutOfMemoryError:
                pass
            _limpiar()
            for batch in BATCHES:
                try:
                    memoria, segundos = medir_entrenamiento(modelo, imgsz, batch, dispositivo)
                    print(f"{modelo},{imgsz},{batch},{memoria:.2f},{segundos:.3f},0,{inferencia}", flush=True)
                    _limpiar()
                except torch.cuda.OutOfMemoryError:
                    _limpiar()
                    print(f"{modelo},{imgsz},{batch},,,1,{inferencia}", flush=True)
                    break


if __name__ == "__main__":
    main()
