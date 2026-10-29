import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import pandas as pd

from src import config

VISTAS = {"laterali", "laterald", "frontal", "diagonali", "diagonald", "diagonali2", "diagonald2"}
VISTAS_LATERALES = {"laterali", "laterald"}
FRANJAS = {"manana", "mediodia", "tarde"}
YACIMIENTOS = {"canadon-amarillo", "canadon-leon", "estacion-fernandez-oro"}
RESOLUCIONES = {(3840, 2160), (1920, 1080)}
POZO_ILUMINACION = "CAm-24"

# columnas que tienen que estar completas en todas las filas del alcance
COMPLETAS = [
    "imagen", "video", "toma_id", "video_id", "vista", "ciclo", "t_video_s", "fase", "phash",
    "yacimiento", "pozo", "franja", "fecha_hora", "lat", "lon",
    "ancho", "alto", "brillo", "contraste", "nitidez", "saturacion",
    "temp_c", "humedad_pct", "viento_ms", "nubosidad_pct", "condicion_cielo", "pintura_color",
]
ETIQUETAS = ["caja_x", "caja_y", "caja_w", "caja_h"]

RANGOS = {
    "fase": (0, 1), "brillo": (0, 255), "p1": (0, 255), "p99": (0, 255),
    "pct_quemado": (0, 100), "pct_negro": (0, 100), "humedad_pct": (0, 100),
    "nubosidad_pct": (0, 100), "yolo_conf": (0, 1), "lat": (-55, -21), "lon": (-74, -53),
}


def cargar_manifiesto():
    huella = hashlib.sha256(config.MANIFIESTO.read_bytes()).hexdigest()
    if huella != config.MANIFIESTO_SHA256:
        raise ValueError("El manifiesto cambio: la huella no coincide con la de config.py")
    d = pd.read_csv(config.MANIFIESTO)
    d["fecha_hora"] = pd.to_datetime(d["fecha_hora"], errors="coerce")
    d["ruta"] = d["imagen"].str.replace(config.PREFIJO_ORIGINAL, str(config.DATOS) + "/", regex=False)
    return d


def validar(d):
    """Devuelve una fila por regla que no se cumple, con cuantas filas la rompen y un ejemplo."""
    problemas = []

    def regla(nombre, malas):
        if malas.any():
            problemas.append({"regla": nombre, "filas": int(malas.sum()),
                              "ejemplo": d.loc[malas, "imagen"].iloc[0].rsplit("/", 1)[-1]})

    regla("imagen repetida", d["imagen"].duplicated(keep=False))
    regla("vista desconocida", ~d["vista"].isin(VISTAS))
    regla("franja desconocida", ~d["franja"].isin(FRANJAS))
    regla("yacimiento desconocido", ~d["yacimiento"].isin(YACIMIENTOS))
    regla("resolucion inesperada", ~pd.Series(list(zip(d["ancho"], d["alto"])), index=d.index).isin(RESOLUCIONES))
    regla("fecha_hora no se entiende", d["fecha_hora"].isna())
    for c in COMPLETAS:
        regla(f"falta {c}", d[c].isna())
    for c, (lo, hi) in RANGOS.items():
        regla(f"{c} fuera de [{lo}, {hi}]", d[c].notna() & ~d[c].between(lo, hi))
    regla("ya tiene etiqueta (se esperaba vacia)", d[ETIQUETAS].notna().any(axis=1))

    # cada nivel de identidad tiene que colgar de uno solo del nivel de arriba
    for hijo, padre in [("pozo", "yacimiento"), ("video_id", "pozo"), ("toma_id", "video_id"), ("toma_id", "vista")]:
        varios = d.groupby(hijo)[padre].nunique()
        regla(f"{hijo} con mas de un {padre}", d[hijo].isin(varios[varios > 1].index))

    return pd.DataFrame(problemas, columns=["regla", "filas", "ejemplo"])


def filtrar_alcance(d):
    """Laterales sin el pozo de iluminacion. Devuelve el alcance y el registro de cada filtro."""
    pasos = [("manifiesto completo", d)]
    d = d[d["vista"].isin(VISTAS_LATERALES)]
    pasos.append(("solo vistas laterales", d))
    d = d[d["pozo"] != POZO_ILUMINACION]
    pasos.append((f"sin {POZO_ILUMINACION}", d))
    registro = pd.DataFrame([{"paso": p, "fotos": len(x), "pozos": x["pozo"].nunique(),
                              "tomas": x["toma_id"].nunique()} for p, x in pasos])
    return d.copy(), registro


def _leer(ruta):
    img = cv2.imread(ruta)
    if img is None:
        return False, None, None
    alto, ancho = img.shape[:2]
    return True, ancho, alto


def verificar_imagenes(d, hilos=8):
    """Abre cada foto y compara su resolucion real con la del manifiesto."""
    with ThreadPoolExecutor(hilos) as ex:
        leidas = list(ex.map(_leer, d["ruta"]))
    v = pd.DataFrame(leidas, columns=["abre", "ancho_real", "alto_real"], index=d.index)
    v["imagen"] = d["imagen"]
    v["existe"] = d["ruta"].map(os.path.exists)
    v["resolucion_ok"] = (v["ancho_real"] == d["ancho"]) & (v["alto_real"] == d["alto"])
    return v
