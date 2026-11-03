import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

SEMILLA = 42

MANIFIESTO = RAIZ / "data" / "raw" / "manifiesto.csv"
MANIFIESTO_SHA256 = "3059710eba8c8886181060b3ca5844668798cf22f39d9928d74e9c09b6e6ea09"
MANIFIESTO_FILAS = 14110
MANIFIESTO_COLUMNAS = 88

# El manifiesto guarda rutas absolutas de la maquina donde se generaron las capturas.
# AIB_DATOS es la carpeta que en esta maquina contiene capturas/ (la misma estructura).
PREFIJO_ORIGINAL = "/mnt/hdd/YoloModels/aib/"
DATOS = Path(os.environ.get("AIB_DATOS", RAIZ.parent / "dataset"))

FIGURAS = RAIZ / "docs" / "img" / "eda"
FIGURAS_ANOTACION = RAIZ / "docs" / "img" / "anotacion"
FIGURAS_EVALUACION = RAIZ / "docs" / "img" / "evaluacion"
PROCESADOS = RAIZ / "data" / "processed"

CAJAS = PROCESADOS / "cajas.csv"
CAJAS_SHA256 = "e94b31a2d3650d46fce6a9ab774af7873b0041cac57b3d9860d763317ca08e46"
