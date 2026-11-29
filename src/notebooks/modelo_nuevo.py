"""Datos y split del modelo nuevo. Las decisiones están explicadas en 07_modelo_nuevo.ipynb.

El modelo nuevo (v2) entrena con los 43 pozos del MVP, CAm-24 y los pozos nuevos de noviembre (CAm-31, CAm-36, CAm-250 y
una toma nueva de E01). Lee data/raw/manifiesto_v2.csv y data/processed/cajas_v2.csv, que son los archivos del MVP con
las filas nuevas al final, y el split del MVP para saber dónde estaba cada pozo antes.

La versión 3 suma las fotos del test nuevo (manifiesto_v3.csv, cajas_v3.csv y split_v3.csv, que son los del v2 con esas
filas al final). El test nuevo solo, para medir el MVP y el v2, sale de fotos_test().
"""
import numpy as np
import pandas as pd

from src.notebooks import config, datos

# Pozos que son el mismo aparato, o vecinos que se ven en las fotos del otro. Van siempre al mismo conjunto.
GRUPOS = {"A02": "A02+A11+CAm-250", "A11": "A02+A11+CAm-250", "CAm-250": "A02+A11+CAm-250",
          "P07": "P07+P08", "P08": "P07+P08", "P13": "P13+P15", "P15": "P13+P15", "P02": "P02+P03", "P03": "P02+P03"}
# Diseño del yugo, mirando los recortes. Los demás pozos usan el tipo de yugo del MVP.
DISENO = {"E02": "lazos con eslinga negra", "E06": "lazos con eslinga negra", "E05": "lazos amarillo",
          "CAm-31": "cilindrico", "CAm-36": "cilindrico",
          # pozos nuevos del test (versión 3)
          "CAm-7": "cilindrico", "CAm-14": "cilindrico", "CL-1845": "bloque", "CL-1854": "bloque"}
PINTURA_NUEVOS = {"CAm-24": "rojo", "CAm-31": "negro", "CAm-36": "negro", "CAm-250": "óxido"}

# El split
ATRIBUTOS = ["yacimiento", "diseno", "pintura", "resolucion", "contraluz", "franja", "vista"]
FIJOS_TRAIN = {"CAm-24", "E05", "CAm-36", "CAm-31"}
REQUERIDAS_EN_VAL = {"yacimiento": ["canadon-amarillo", "canadon-leon", "estacion-fernandez-oro"],
                     "diseno": ["lazos", "bloque", "lazos con eslinga negra"], "resolucion": ["1080p"],
                     "contraluz": ["True"], "pintura": ["rojo", "óxido"]}
OBJETIVO_VAL = 0.18  # fracción de las fotos que se busca dejar en val
ITERACIONES = 200_000
FOTOS_POR_TOMA_CAM24 = 20


ARCHIVOS = {"v2": (config.MANIFIESTO_V2, config.CAJAS_V2, config.SPLIT_V2),
            "v3": (config.MANIFIESTO_V3, config.CAJAS_V3, config.SPLIT_V3)}


def cargar(version="v2"):
    """Las fotos laterales de las tomas anotadas, con el lado corregido y los atributos que usa el split.

    Devuelve (fotos, cajas, registro), donde registro cuenta las fotos que saca la limpieza de las vistas.
    """
    manifiesto, archivo_cajas, _ = ARCHIVOS[version]
    d = datos.cargar_manifiesto(manifiesto)
    cajas = datos.cargar_cajas(archivo_cajas)
    d["vista"] = d["vista"].replace(datos.CORRECCIONES_VISTA)
    anotadas = set(d.loc[d["imagen"].isin(cajas["imagen"]), "toma_id"])
    laterales = d[d["vista"].isin(datos.VISTAS_LATERALES) & d["toma_id"].isin(anotadas)]
    a, registro = datos.limpiar_alcance(d, laterales)
    a = datos.corregir_pintura(a)
    mvp = pd.read_csv(config.PROCESADOS / "split.csv").set_index("pozo")
    a["nuevo"] = ~a["pozo"].isin(mvp.index)
    a["resolucion"] = a["ancho"].map({3840: "4K", 1920: "1080p"})
    a["contraluz"] = a["toma_id"].isin(datos.TOMAS_CONTRALUZ)
    a["pozo_fisico"] = a["pozo"].map(GRUPOS).fillna(a["pozo"])
    a["diseno"] = a["pozo"].map(DISENO).fillna(a["pozo"].map(mvp["tipo_yugo"])).fillna("lazos")
    a["pintura"] = a["pozo"].map(mvp["pintura"]).fillna(a["pozo"].map(PINTURA_NUEVOS))
    a["conjunto_mvp"] = a["pozo"].map(mvp["conjunto"]).fillna("no estaba")
    a["n_cajas"] = a["imagen"].map(cajas.groupby("imagen").size()).fillna(0).astype(int)
    primera = cajas[cajas["caja"] == 1].set_index("imagen")
    for k in ("cx", "cy", "w", "h"):
        a[k] = a["imagen"].map(primera[k])
    a["origen"] = a["imagen"].map(primera["origen"]).fillna("sin caja")
    a["lado_1536"] = np.maximum(a["w"] * 1536, a["h"] * 1536 * a["alto"] / a["ancho"])  # lado del yugo a imgsz 1536
    return a, cajas, registro


def submuestra_cam24(a, por_toma=FOTOS_POR_TOMA_CAM24):
    """De cada toma de CAm-24 se queda con 20 de las 40 fotos, una sí y una no en la fase. El resto queda igual."""
    partes = [a[a["pozo"] != "CAm-24"]]
    for _, g in a[a["pozo"] == "CAm-24"].sort_values(["toma_id", "fase"]).groupby("toma_id", sort=True):
        partes.append(g.iloc[::max(1, len(g) // por_toma)].head(por_toma))
    return pd.concat(partes)


def matrices(a):
    """Fotos por pozo físico y por categoría de cada atributo."""
    grupos = sorted(a["pozo_fisico"].unique())
    m = {at: pd.crosstab(a["pozo_fisico"], a[at].astype(str)).reindex(grupos).fillna(0) for at in ATRIBUTOS}
    total = a.groupby("pozo_fisico").size().reindex(grupos)
    return grupos, m, total


def puntaje(en_val, m, total, objetivo):
    """Qué tan distintos quedan train y val: la suma, atributo por atributo, de la diferencia entre sus proporciones,
    más la distancia entre la fracción de fotos en val y el objetivo. Más bajo es mejor."""
    v = en_val.astype(float)
    s = 0.0
    for x in m.values():
        xv, xt = v @ x.values, (1 - v) @ x.values
        s += 0.5 * np.abs(xv / xv.sum() - xt / xt.sum()).sum()
    fraccion = (v @ total.values) / total.values.sum()
    return s + 2 * abs(fraccion - objetivo), fraccion


def buscar_split(a, fijos_train=FIJOS_TRAIN, objetivo=OBJETIVO_VAL, iteraciones=ITERACIONES, semilla=config.SEMILLA,
                 min_grupos=8, requeridas=REQUERIDAS_EN_VAL):
    """Prueba repartos al azar de los pozos físicos libres y se queda con el de menor puntaje que cumple los requisitos.

    Cada reparto pone entre min_grupos y min_grupos + 5 pozos físicos en val. `requeridas` dice qué categorías tienen
    que aparecer en val. Devuelve el conjunto de cada pozo físico y el puntaje.
    """
    grupos, m, total = matrices(a)
    libres = np.array([g not in fijos_train for g in grupos])
    rng = np.random.default_rng(semilla)
    mejor, mejor_puntaje = None, np.inf
    for _ in range(iteraciones):
        k = rng.integers(min_grupos, min_grupos + 6)
        en_val = np.zeros(len(grupos), bool)
        en_val[rng.choice(np.where(libres)[0], size=k, replace=False)] = True
        cumple = True
        for atributo, categorias in (requeridas or {}).items():
            presentes = (en_val.astype(float) @ m[atributo].values) > 0
            if not all(presentes[list(m[atributo].columns).index(c)] for c in categorias):
                cumple = False
                break
        if not cumple:
            continue
        s, _ = puntaje(en_val, m, total, objetivo)
        if s < mejor_puntaje:
            mejor, mejor_puntaje = en_val.copy(), s
    return pd.Series(np.where(mejor, "val", "train"), index=grupos, name="conjunto"), mejor_puntaje


def balance(a, conjunto):
    """Porcentaje de fotos de cada categoría en train y en val, atributo por atributo."""
    a = a.assign(conjunto=a["pozo_fisico"].map(conjunto))
    filas = []
    for atributo in ATRIBUTOS:
        t = pd.crosstab(a[atributo].astype(str), a["conjunto"], normalize="columns").mul(100).round(1)
        for categoria, r in t.iterrows():
            filas.append({"atributo": atributo, "categoria": categoria, "train %": r.get("train", 0),
                          "val %": r.get("val", 0)})
    return pd.DataFrame(filas)


def fotos(version="v2"):
    """Las fotos que entran al entrenamiento del modelo nuevo (v2) o de la versión 3, con su conjunto según el split."""
    a, _, _ = cargar(version)
    b = submuestra_cam24(a)
    conjunto = pd.read_csv(ARCHIVOS[version][2], index_col="pozo")["conjunto"]
    b["conjunto"] = b["pozo"].map(conjunto)
    return b[b["conjunto"].notna()]


def fotos_test(cual="nuevo"):
    """Las fotos del test nuevo, o con cual="v3" las del test del v3, con el grupo de cada toma (pozo_nuevo o
    mismo_pozo) y si la carrera es real o simulada con la cámara."""
    manifiesto, archivo_tomas = {"nuevo": (config.MANIFIESTO_TEST, config.TOMAS_TEST),
                                 "v3": (config.MANIFIESTO_TEST_V3, config.TOMAS_TEST_V3)}[cual]
    t = datos.cargar_manifiesto(manifiesto)
    tomas = pd.read_csv(archivo_tomas, index_col="toma_id")
    t = t.join(tomas[["grupo", "carrera"]], on="toma_id")
    t["pozo_fisico"] = t["pozo"].map(GRUPOS).fillna(t["pozo"])
    return t


def fuga(b):
    """Cuántos pozos físicos, pozos, videos y tomas aparecen en más de un conjunto. Todo tiene que dar 0."""
    return {col: int((b.groupby(col)["conjunto"].nunique() > 1).sum())
            for col in ("pozo_fisico", "pozo", "video_id", "toma_id")}
