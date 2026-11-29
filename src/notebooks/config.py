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

# Test nuevo: videos de noviembre que no usó ningún modelo para entrenar. tomas_test.csv dice el grupo de cada toma
# (pozo_nuevo o mismo_pozo) y si la carrera es real o simulada con la cámara.
MANIFIESTO_TEST = RAIZ / "data" / "raw" / "manifiesto_test.csv"
TOMAS_TEST = PROCESADOS / "tomas_test.csv"
CAJAS_TEST = PROCESADOS / "cajas_test.csv"

# Versión 3 (07_modelo_nuevo.ipynb, sección 9): los archivos del v2 con las filas del test nuevo agregadas al final,
# así el v2 sigue leyendo los suyos sin cambios. El v3 entrenó con el test nuevo, así que no tiene test.
MANIFIESTO_V3 = RAIZ / "data" / "raw" / "manifiesto_v3.csv"
CAJAS_V3 = PROCESADOS / "cajas_v3.csv"
SPLIT_V3 = PROCESADOS / "split_v3.csv"

# Test del v3: videos del 28/11 de CAm-14, CAm-31 y E05, los pozos donde fallaba el v2. El v3 entrenó con esos pozos
# pero no con estos videos.
MANIFIESTO_TEST_V3 = RAIZ / "data" / "raw" / "manifiesto_test_v3.csv"
TOMAS_TEST_V3 = PROCESADOS / "tomas_test_v3.csv"
CAJAS_TEST_V3 = PROCESADOS / "cajas_test_v3.csv"
