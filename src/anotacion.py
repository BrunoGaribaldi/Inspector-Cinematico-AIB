import json

import numpy as np
import pandas as pd

from src import calidad

CONJUNTOS = ["train", "val", "test"]
SIN_PREANOTACION = {"test"}  # en test se anota desde cero: la referencia no sale de las cajas del modelo viejo
ETIQUETA = "rod_head"

CONFIG_LABEL_STUDIO = f"""<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <RectangleLabels name="label" toName="image">
    <Label value="{ETIQUETA}" background="#e34948"/>
  </RectangleLabels>
</View>
"""


def _orden_en_toma(g):
    """Ordena las fotos de una toma: primero repartidas a lo largo de la carrera y distintas entre si.

    Arranca por un extremo de la carrera y despues elige siempre la foto mas lejos (en fase)
    de las ya elegidas, asi la segunda es el otro extremo. Las casi duplicadas de una ya elegida quedan para el final.
    """
    g = g.sort_values("fase")
    fase = g["fase"].to_numpy()
    huella = np.array([int(x, 16) for x in g["phash"]], dtype=np.uint64)
    pendientes = list(range(len(g)))
    elegidas = []
    while pendientes:
        if not elegidas:
            i = pendientes[0]
        else:
            distintas = [p for p in pendientes
                         if calidad._bits_distintos(huella[elegidas] ^ huella[p]).min() > calidad.UMBRAL_CASI_DUPLICADO]
            candidatas = distintas or pendientes
            lejania = [np.abs(fase[elegidas] - fase[p]).min() for p in candidatas]
            i = candidatas[int(np.argmax(lejania))]
        elegidas.append(i)
        pendientes.remove(i)
    return pd.Series(range(len(g)), index=g.index[elegidas])


def priorizar(a):
    """Agrega el orden de prioridad de cada foto dentro de su pozo.

    Las tomas de un pozo se intercalan (la 1.a de cada toma, despues la 2.a, ...), asi que cortar
    la lista en cualquier punto deja a todos los pozos con la misma cantidad de fotos.
    """
    a = a.copy()
    a["orden_toma"] = pd.concat([_orden_en_toma(g) for _, g in a.groupby("toma_id")])
    a = a.sort_values(["pozo", "orden_toma", "toma_id"])
    a["orden_pozo"] = a.groupby("pozo").cumcount()
    return a


def armar_lista(a, asignacion):
    """Las fotos de cada conjunto, ordenadas, con la marca de si llevan pre-anotacion."""
    a = priorizar(a)
    a["conjunto"] = a["pozo"].map(asignacion)
    a["preanotada"] = (~a["conjunto"].isin(SIN_PREANOTACION)) & a["yolo_conf"].notna()
    a = a.sort_values(["conjunto", "orden_pozo", "pozo"])
    a["orden"] = a.groupby("conjunto").cumcount() + 1
    return a


def _ruta_label_studio(imagen):
    relativa = imagen.split("/capturas/", 1)[1]
    return f"/data/local-files/?d=capturas/{relativa}"


def tarea(r):
    t = {"data": {"image": _ruta_label_studio(r["imagen"]), "orden": int(r["orden"]), "pozo": r["pozo"],
                  "toma": r["toma_id"], "conjunto": r["conjunto"]}}
    if r["preanotada"]:
        W, H = float(r["ancho"]), float(r["alto"])
        t["predictions"] = [{
            "model_version": "yolov26x_produccion",
            "score": float(r["yolo_conf"]),
            "result": [{
                "from_name": "label", "to_name": "image", "type": "rectanglelabels",
                "original_width": int(W), "original_height": int(H),
                # el manifiesto guarda el centro de la caja; Label Studio quiere la esquina, en %
                "value": {"x": max(0.0, 100 * (r["yolo_x"] - r["yolo_w"] / 2) / W),
                          "y": max(0.0, 100 * (r["yolo_y"] - r["yolo_h"] / 2) / H),
                          "width": 100 * r["yolo_w"] / W, "height": 100 * r["yolo_h"] / H,
                          "rotation": 0, "rectanglelabels": [ETIQUETA]},
            }],
        }]
    return t


def exportar(lista, carpeta):
    """Un archivo de tareas por conjunto, mas la configuracion de Label Studio."""
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "labelstudio_config.xml").write_text(CONFIG_LABEL_STUDIO, encoding="utf-8")
    archivos = {}
    for conjunto in CONJUNTOS:
        g = lista[lista["conjunto"] == conjunto].sort_values("orden")
        ruta = carpeta / f"labelstudio_{conjunto}.json"
        ruta.write_text(json.dumps([tarea(r) for _, r in g.iterrows()], ensure_ascii=False), encoding="utf-8")
        archivos[conjunto] = (ruta.name, len(g))
    columnas = ["orden", "imagen", "pozo", "toma_id", "conjunto", "preanotada", "orden_pozo", "fase"]
    lista[columnas].to_csv(carpeta / "anotar.csv", index=False)
    return archivos
