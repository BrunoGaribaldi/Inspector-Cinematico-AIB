import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]  # src/notebooks/config.py -> raiz del proyecto

SEMILLA = 42

MANIFIESTO = RAIZ / "data" / "raw" / "manifiesto.csv"
MANIFIESTO_FILAS = 14110
MANIFIESTO_COLUMNAS = 88

# El manifiesto guarda rutas absolutas de la maquina donde se generaron las capturas.
# AIB_DATOS es la carpeta que en esta maquina contiene capturas/ (la misma estructura).
PREFIJO_ORIGINAL = "/mnt/hdd/YoloModels/aib/"
DATOS = Path(os.environ.get("AIB_DATOS", RAIZ.parent / "trabajo" / "dataset"))

FIGURAS = RAIZ / "docs" / "img" / "eda"
FIGURAS_ANOTACION = RAIZ / "docs" / "img" / "anotacion"
FIGURAS_EVALUACION = RAIZ / "docs" / "img" / "evaluacion"
FIGURAS_OPENCV = RAIZ / "docs" / "img" / "opencv"
FIGURAS_COMPARACION = RAIZ / "docs" / "img" / "comparacion"
PROCESADOS = RAIZ / "data" / "processed"

CAJAS = PROCESADOS / "cajas.csv"
