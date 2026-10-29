import json

import numpy as np
import pandas as pd

from src import calidad, config

ANOTADORES = ["bautista", "bruno"]
ORDEN_CONJUNTOS = ["val", "test", "train"]  # la evaluacion se anota primero y completa
SIN_PREANOTACION = {"test"}  # en test se anota desde cero: la referencia no sale de las cajas del modelo viejo
FOTOS_ACUERDO = 60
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


def elegir_acuerdo(a, n=FOTOS_ACUERDO, semilla=config.SEMILLA):
    """Fotos que anotan los dos por separado: un tercio por yacimiento, de las mas prioritarias,
    incluyendo las condiciones dificiles marcadas en el paso 5 y el pozo E02."""
    rng = np.random.default_rng(semilla)
    candidatas = a[a["orden_pozo"] < 15]
    forzadas = []
    for marca in ["contraluz", "destello", "nitidez_baja"]:
        forzadas += list(rng.choice(a.index[a[marca]], size=2, replace=False))
    forzadas += list(rng.choice(candidatas.index[candidatas["pozo"] == "E02"], size=4, replace=False))
    elegidas = set(forzadas)
    por_yacimiento = n // a["yacimiento"].nunique()
    for yac, g in candidatas.groupby("yacimiento"):
        ya = sum(1 for i in elegidas if a.loc[i, "yacimiento"] == yac)
        resto = g.index.difference(list(elegidas))
        elegidas |= set(rng.choice(resto, size=max(0, por_yacimiento - ya), replace=False))
    return pd.Index(sorted(elegidas))


def armar_lista(a, asignacion):
    """Lista completa para anotar: orden global, conjunto, anotador y si lleva pre-anotacion."""
    a = priorizar(a)
    a["conjunto"] = a["pozo"].map(asignacion)
    a["acuerdo"] = a.index.isin(elegir_acuerdo(a))

    principal = a[~a["acuerdo"]].copy()
    principal["anotador"] = ""
    for k, (_, g) in enumerate(principal.sort_values("pozo").groupby("pozo")):
        turno = [ANOTADORES[(k + j) % 2] for j in range(len(g))]
        principal.loc[g.sort_values("orden_pozo").index, "anotador"] = turno
    a["anotador"] = principal["anotador"].reindex(a.index).fillna("los dos")

    a["preanotada"] = (~a["conjunto"].isin(SIN_PREANOTACION)) & (~a["acuerdo"]) & a["yolo_conf"].notna()
    # las fotos de acuerdo cuentan como las primeras de su pozo, asi el total por pozo sigue parejo
    previas = a.groupby("pozo")["acuerdo"].transform("sum")
    turno = a.sort_values("orden_pozo").groupby(["pozo", "acuerdo"]).cumcount() + previas * ~a["acuerdo"]
    clave = a["conjunto"].map({c: i for i, c in enumerate(ORDEN_CONJUNTOS)})
    a = a.assign(_clave=clave, _turno=turno).sort_values(["acuerdo", "_clave", "_turno", "pozo"], ascending=[False, True, True, True])
    a["orden"] = range(1, len(a) + 1)
    return a.drop(columns=["_clave", "_turno"])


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
    """Un archivo de tareas por anotador y uno de acuerdo (para los dos), mas la configuracion."""
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "labelstudio_config.xml").write_text(CONFIG_LABEL_STUDIO, encoding="utf-8")
    archivos = {}
    grupos = {"acuerdo": lista[lista["acuerdo"]], **{p: lista[lista["anotador"] == p] for p in ANOTADORES}}
    for nombre, g in grupos.items():
        ruta = carpeta / f"labelstudio_{nombre}.json"
        ruta.write_text(json.dumps([tarea(r) for _, r in g.sort_values("orden").iterrows()], ensure_ascii=False), encoding="utf-8")
        archivos[nombre] = (ruta.name, len(g))
    columnas = ["orden", "imagen", "pozo", "toma_id", "conjunto", "anotador", "acuerdo", "preanotada", "orden_pozo", "fase"]
    lista[columnas].to_csv(carpeta / "anotar.csv", index=False)
    return archivos
