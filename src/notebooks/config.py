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

# Modelo nuevo (07_modelo_nuevo.ipynb). Son copias de los archivos del MVP con las filas nuevas agregadas al final,
# así los cuadernos del MVP siguen leyendo los suyos sin cambios.
MANIFIESTO_V2 = RAIZ / "data" / "raw" / "manifiesto_v2.csv"
MANIFIESTO_V2_FILAS = 14360
CAJAS_V2 = PROCESADOS / "cajas_v2.csv"
SPLIT_V2 = PROCESADOS / "split_v2.csv"
FIGURAS_MODELO_NUEVO = RAIZ / "docs" / "img" / "modelo_nuevo"
