"""Arma el dataset en el formato de YOLO y entrena. Las decisiones estan explicadas en 03_entrenamiento.ipynb.

    python -m src.notebooks.entrenamiento --modelo yolo26m.pt --imgsz 1536 --batch 6

Para armar el dataset hacen falta data/raw/manifiesto.csv, data/processed/cajas.csv y split.csv, y las fotos
en AIB_DATOS.
"""
import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.notebooks import anotacion, config, datos, split

DATASET = config.PROCESADOS / "yolo"
CORRIDAS = config.RAIZ / "models" / "corridas"

# Lo que no aparece aca queda con el valor por defecto de Ultralytics
PARAMETROS = {
    "epochs": 300,
    "patience": 50,
    "single_cls": True,
    "seed": config.SEMILLA,
    "deterministic": True,
    "cache": False,
    "workers": 8,
    "flipud": 0.0,  # el yugo cuelga del balancin: nunca aparece dado vuelta
    "plots": True,
}

MEMORIA_GB = 24  # la RTX 3090 del entrenamiento
MARGEN = 0.9  # se deja un 10 % libre: si la memoria se llena, el entrenamiento se corta entero


def batch_maximo(medidas, memoria_gb=MEMORIA_GB, margen=MARGEN):
    """El batch mas grande que entra en la GPU para cada modelo e imgsz, a partir de lo que midio src/notebooks/medir_gpu.py.

    Para cada modelo se ajusta memoria = base + por_foto * batch * (imgsz / 640)^2 con las combinaciones que entraron,
    y se despeja el batch para memoria_gb * margen. Las combinaciones grandes quedan fuera de lo medido, asi que ahi
    es una extrapolacion.
    """
    tamanos = sorted(medidas["imgsz"].unique())
    filas = {}
    for modelo, g in medidas[medidas["oom"] == 0].groupby("modelo", sort=False):
        X = np.c_[np.ones(len(g)), g["batch"] * (g["imgsz"] / 640) ** 2]
        (base, por_foto), *_ = np.linalg.lstsq(X, g["memoria_gb"], rcond=None)
        filas[modelo] = {s: int((memoria_gb * margen - base) / (por_foto * (s / 640) ** 2)) for s in tamanos}
    return pd.DataFrame(filas).T.rename_axis(index="modelo", columns="imgsz")


def lineas_de_etiqueta(cajas):
    """Una linea por caja en el formato de YOLO: clase, centro y tamano como fraccion de la foto."""
    return [f"0 {r.cx:.6f} {r.cy:.6f} {r.w:.6f} {r.h:.6f}" for r in cajas.itertuples()]


def armar_dataset(destino=DATASET):
    """Crea images/ y labels/ por conjunto, con enlaces a las fotos para no duplicarlas, y el data.yaml."""
    d = datos.corregir_manifiesto(datos.cargar_manifiesto())
    a, _ = datos.filtrar_alcance(d)
    a, _ = datos.limpiar_alcance(d, a)
    cajas = datos.cargar_cajas()
    conjunto = pd.read_csv(config.PROCESADOS / "split.csv", index_col="pozo")["conjunto"]
    a["conjunto"] = a["pozo"].map(conjunto)
    assert a["conjunto"].notna().all() and a["imagen"].isin(cajas["imagen"]).all()

    por_foto = {imagen: g for imagen, g in cajas.groupby("imagen")}
    destino = Path(destino)
    # se arma de cero: si quedara un armado anterior con otro split, un pozo podria aparecer en dos conjuntos
    for carpeta in ("images", "labels"):
        shutil.rmtree(destino / carpeta, ignore_errors=True)
    for c in split.CONJUNTOS:
        (destino / "images" / c).mkdir(parents=True, exist_ok=True)
        (destino / "labels" / c).mkdir(parents=True, exist_ok=True)
    for r in a.itertuples():
        nombre = Path(r.ruta).name
        foto = destino / "images" / r.conjunto / nombre
        if not foto.exists():
            os.symlink(r.ruta, foto)
        etiqueta = destino / "labels" / r.conjunto / f"{Path(nombre).stem}.txt"
        etiqueta.write_text("\n".join(lineas_de_etiqueta(por_foto[r.imagen])) + "\n", encoding="utf-8")

    yaml = destino / "data.yaml"
    yaml.write_text(f"path: {destino.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                    f"names:\n  0: {anotacion.ETIQUETA}\n", encoding="utf-8")
    return yaml


def entrenar(modelo, imgsz, batch, nombre=None, destino=DATASET, **cambios):
    from ultralytics import YOLO  # solo hace falta en la maquina donde se entrena

    yaml = armar_dataset(destino)
    nombre = nombre or f"{Path(modelo).stem}_{imgsz}_b{batch}"
    return YOLO(modelo).train(data=str(yaml), imgsz=imgsz, batch=batch, device=0, project=str(CORRIDAS), name=nombre,
                              **{**PARAMETROS, **cambios})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena el detector del yugo.")
    parser.add_argument("--modelo", default="yolo26m.pt")
    parser.add_argument("--imgsz", type=int, default=1536)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--nombre")
    args = parser.parse_args()
    entrenar(args.modelo, args.imgsz, args.batch, args.nombre)
