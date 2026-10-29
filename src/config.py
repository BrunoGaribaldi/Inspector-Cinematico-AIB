import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

SEMILLA = 42

MANIFIESTO = RAIZ / "data" / "raw" / "manifiesto.csv"
MANIFIESTO_SHA256 = "21fa4148e8df483560826aa6f65c63fe7b8e569f6a2c6016e789d2bdb383bd67"
MANIFIESTO_FILAS = 13690
MANIFIESTO_COLUMNAS = 88

# El manifiesto guarda rutas absolutas de la maquina donde se generaron las capturas.
# AIB_DATOS es la carpeta que en esta maquina contiene capturas/ (la misma estructura).
PREFIJO_ORIGINAL = "/mnt/hdd/YoloModels/aib/"
DATOS = Path(os.environ.get("AIB_DATOS", RAIZ.parent / "dataset"))

FIGURAS = RAIZ / "docs" / "img" / "eda"
PROCESADOS = RAIZ / "data" / "processed"
