"""Arma el dataset en el formato de YOLO y entrena. Las decisiones estan explicadas en 03_entrenamiento.ipynb.

    python -m src.notebooks.entrenamiento --modelo yolo26m.pt --imgsz 1536 --batch 6
    python -m src.notebooks.entrenamiento --modelo yolo26m.pt --imgsz 1536 --batch 6 --modelo-nuevo
    python -m src.notebooks.entrenamiento --modelo yolo26m.pt --imgsz 1536 --batch 6 --modelo-nuevo --version v3

Para armar el dataset hacen falta data/raw/manifiesto.csv, data/processed/cajas.csv y split.csv, y las fotos
en AIB_DATOS. El modelo nuevo usa manifiesto_v2.csv, cajas_v2.csv y split_v2.csv, y la versión 3 los _v3
(07_modelo_nuevo.ipynb).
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


def _fotos_mvp():
    d = datos.corregir_manifiesto(datos.cargar_manifiesto())
    a, _ = datos.filtrar_alcance(d)
    a, _ = datos.limpiar_alcance(d, a)
    conjunto = pd.read_csv(config.PROCESADOS / "split.csv", index_col="pozo")["conjunto"]
    a["conjunto"] = a["pozo"].map(conjunto)
    return a


def armar_dataset(destino=DATASET, modelo_nuevo=False, version="v2"):
    """Crea images/ y labels/ por conjunto, con enlaces a las fotos para no duplicarlas, y el data.yaml.

    Con modelo_nuevo=True usa las fotos, las cajas y el split del modelo nuevo (07_modelo_nuevo.ipynb), que solo
    tiene train y val. Ahí hay fotos sin caja, con el yugo fuera de cuadro, que llevan la etiqueta vacía.
    `version` elige entre el modelo nuevo (v2) y la versión 3, que suma las fotos del test nuevo.
    """
    if modelo_nuevo:
        from src.notebooks import modelo_nuevo as mn
        a, cajas, conjuntos = mn.fotos(version), datos.cargar_cajas(mn.ARCHIVOS[version][1]), ["train", "val"]
    else:
        a, cajas, conjuntos = _fotos_mvp(), datos.cargar_cajas(), split.CONJUNTOS
        assert a["imagen"].isin(cajas["imagen"]).all()
    assert a["conjunto"].notna().all() and a["conjunto"].isin(conjuntos).all()

    por_foto = {imagen: g for imagen, g in cajas.groupby("imagen")}
    destino = Path(destino)
    # se arma de cero: si quedara un armado anterior con otro split, un pozo podria aparecer en dos conjuntos
    for carpeta in ("images", "labels"):
        shutil.rmtree(destino / carpeta, ignore_errors=True)
    for c in conjuntos:
        (destino / "images" / c).mkdir(parents=True, exist_ok=True)
        (destino / "labels" / c).mkdir(parents=True, exist_ok=True)
    for r in a.itertuples():
        nombre = Path(r.ruta).name
        foto = destino / "images" / r.conjunto / nombre
        if not foto.exists():
            os.symlink(r.ruta, foto)
        etiqueta = destino / "labels" / r.conjunto / f"{Path(nombre).stem}.txt"
        lineas = lineas_de_etiqueta(por_foto[r.imagen]) if r.imagen in por_foto else []
        etiqueta.write_text("".join(f"{x}\n" for x in lineas), encoding="utf-8")

    yaml = destino / "data.yaml"
    yaml.write_text(f"path: {destino.resolve()}\n" + "".join(f"{c}: images/{c}\n" for c in conjuntos)
                    + f"names:\n  0: {anotacion.ETIQUETA}\n", encoding="utf-8")
    return yaml


def entrenar(modelo, imgsz, batch, nombre=None, destino=DATASET, modelo_nuevo=False, version="v2", **cambios):
    from ultralytics import YOLO  # solo hace falta en la maquina donde se entrena

    yaml = armar_dataset(destino, modelo_nuevo, version)
    nombre = nombre or f"{Path(modelo).stem}_{imgsz}_b{batch}{f'_{version}' if modelo_nuevo else ''}"
    return YOLO(modelo).train(data=str(yaml), imgsz=imgsz, batch=batch, device=0, project=str(CORRIDAS), name=nombre,
                              **{**PARAMETROS, **cambios})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena el detector del yugo.")
    parser.add_argument("--modelo", default="yolo26m.pt")
    parser.add_argument("--imgsz", type=int, default=1536)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--nombre")
    parser.add_argument("--modelo-nuevo", action="store_true", help="con los datos y el split del modelo nuevo")
    parser.add_argument("--version", choices=["v2", "v3"], default="v2", help="con --modelo-nuevo: v2, o v3 que suma el test nuevo")
    args = parser.parse_args()
    destino = DATASET.with_name(f"yolo_{args.version}") if args.modelo_nuevo else DATASET
    entrenar(args.modelo, args.imgsz, args.batch, args.nombre, destino, args.modelo_nuevo, args.version)
