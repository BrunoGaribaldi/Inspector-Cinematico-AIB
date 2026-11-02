import hashlib

import numpy as np
import pandas as pd

from src import config

VISTAS = {"laterali", "laterald", "frontal", "diagonali", "diagonald", "diagonali2", "diagonald2"}
VISTAS_LATERALES = {"laterali", "laterald"}
FRANJAS = {"manana", "mediodia", "tarde"}
YACIMIENTOS = {"canadon-amarillo", "canadon-leon", "estacion-fernandez-oro"}
RESOLUCIONES = {(3840, 2160), (1920, 1080)}
POZO_ILUMINACION = "CAm-24"
ORIGENES_CAJA = {"humana", "revisada", "propagada"}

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


def cargar_cajas():
    """Una fila por caja anotada: centro y tamano como fraccion de la foto, y de donde salio la caja."""
    huella = hashlib.sha256(config.CAJAS.read_bytes()).hexdigest()
    if huella != config.CAJAS_SHA256:
        raise ValueError("Las cajas cambiaron: la huella no coincide con la de config.py")
    return pd.read_csv(config.CAJAS)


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


UMBRAL_LATERAL = 30  # grados que se tolera alejarse de mirar a 90 del frente
SIGNO_LADO = {"laterali": 1, "laterald": -1}


def _media_circular(grados):
    r = np.deg2rad(grados)
    return np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean()))


def _con_signo(grados):
    return (grados + 180) % 360 - 180


def orientacion(d, a):
    """Angulo de cada foto respecto del frente del equipo, tomado de sus tomas frontales.

    Una lateral pura mira a 90 grados del frente. Se marca no_lateral si se aleja mas de
    UMBRAL_LATERAL, y lado_invertido si mira al lado contrario al que dice su vista.
    Los pozos sin toma frontal quedan con angulo vacio: no se pueden verificar asi.
    """
    frente = d[d["vista"] == "frontal"].groupby("pozo")["gb_yaw"].agg(_media_circular)
    a = a.copy()
    a["angulo_frente"] = _con_signo(a["gb_yaw"] - a["pozo"].map(frente))
    medible = a["angulo_frente"].notna()
    a["no_lateral"] = medible & ((a["angulo_frente"].abs() - 90).abs() > UMBRAL_LATERAL)
    a["lado_invertido"] = medible & (np.sign(a["angulo_frente"]) != a["vista"].map(SIGNO_LADO))
    return a


CORRECCIONES_VISTA = {"diagnali": "diagonali"}


# "contraluz (negro)" no es un color: es una condicion de luz de algunas tomas. Con luz normal
# el yugo de esos 5 pozos se ve oxido (paso 2 de 01_anotacion, 29/10/2026).
CORRECCIONES_PINTURA = {"P03": "óxido", "P04": "óxido", "P19": "óxido", "P26": "óxido", "P27": "óxido"}


def corregir_pintura(d):
    d = d.copy()
    corregir = d["pozo"].isin(CORRECCIONES_PINTURA)
    d.loc[corregir, "pintura_color"] = d.loc[corregir, "pozo"].map(CORRECCIONES_PINTURA)
    return d


# Diseno del yugo segun lo que se ve en los recortes de cada toma (paso 1 de 02_eda). Coincide con la zona.
TIPO_YUGO = {"A": "lazos", "C": "lazos", "E": "lazos", "P": "bloque"}

# Tomas donde el yugo se ve como una silueta oscura, sin el color de la pieza. Marcadas mirando un recorte
# de cada una de las 86 tomas, con ayuda de las medidas de calidad.medir_yugo (paso 4 de 02_eda).
TOMAS_CONTRALUZ = {
    "P02_20261007_105503_laterald_c1", "P03_20261006_152542_laterali_c1", "P03_20261006_193142_laterali_c1",
    "P04_20261006_101910_laterald_c1", "P05_20261006_102414_laterald_c1", "P06_20261006_102725_laterald_c1",
    "P07_20261006_103335_laterali_c1", "P08_20261006_103151_laterald_c1", "P10_20261006_184833_laterald_c2",
    "P11_20261006_184358_laterali_c2", "P12_20261006_125440_laterali_c1", "P12_20261006_183942_laterali_c1",
    "P13_20261006_192223_laterald_c1", "P15_20261006_183602_laterali_c1", "P19_20261008_100854_laterali_c1",
    "P19_20261009_174334_laterali_c1",
}


def corregir_manifiesto(d):
    """Correcciones de etiquetas y columnas derivadas. El archivo congelado no se modifica."""
    d = corregir_pintura(d)
    d["vista"] = d["vista"].replace(CORRECCIONES_VISTA)
    d["resolucion"] = d["ancho"].map({3840: "4K", 1920: "1080p"})
    d["tipo_yugo"] = d["pozo"].str[0].map(TIPO_YUGO)
    d["contraluz_toma"] = d["toma_id"].isin(TOMAS_CONTRALUZ)
    return d


def limpiar_alcance(d, a):
    """Saca las fotos que no son laterales y corrige el lado de las tomas invertidas.

    Decisiones del 29/10/2026, tomadas a partir del paso 2 de 01_anotacion.
    """
    a = orientacion(d, a)
    pasos = [("alcance", a)]
    a = a[~a["no_lateral"]].copy()
    pasos.append(("sin fotos que no son laterales", a))
    invertidas = a["lado_invertido"]
    a.loc[invertidas, "vista"] = a.loc[invertidas, "vista"].map({"laterali": "laterald", "laterald": "laterali"})
    a = orientacion(d, a)
    registro = pd.DataFrame([{"paso": p, "fotos": len(x), "pozos": x["pozo"].nunique(),
                              "tomas": x["toma_id"].nunique()} for p, x in pasos])
    registro["lados_corregidos"] = [0, int(invertidas.sum())]
    return a, registro


def perfil_pozos(a):
    """Una fila por pozo con lo que se usa para describirlo y para repartirlo en el split."""
    return a.groupby("pozo").agg(
        yacimiento=("yacimiento", "first"),
        tipo_yugo=("tipo_yugo", "first"),
        pintura=("pintura_color", "first"),
        fotos=("imagen", "size"),
        videos=("video_id", "nunique"),
        tomas=("toma_id", "nunique"),
        izquierda=("vista", lambda s: int((s == "laterali").sum())),
        derecha=("vista", lambda s: int((s == "laterald").sum())),
        franjas=("franja", "nunique"),
        fotos_1080p=("ancho", lambda s: int((s == 1920).sum())),
    )


def por_toma(a):
    """Una fila por toma. La luz y el clima son de la toma: medirlos por foto los cuenta 40 veces."""
    return a.groupby("toma_id").agg(
        pozo=("pozo", "first"),
        yacimiento=("yacimiento", "first"),
        tipo_yugo=("tipo_yugo", "first"),
        pintura=("pintura_color", "first"),
        franja=("franja", "first"),
        cielo=("condicion_cielo", "first"),
        resolucion=("resolucion", "first"),
        contraluz=("contraluz_toma", "first"),
        fecha=("fecha_hora", lambda s: s.iloc[0].date()),
        fotos=("imagen", "size"),
        lluvia_mm=("lluvia_mm", "max"),
        humedad_pct=("humedad_pct", "mean"),
        radiacion_wm2=("radiacion_wm2", "mean"),
        visibilidad_m=("visibilidad_m", "mean"),
    )
