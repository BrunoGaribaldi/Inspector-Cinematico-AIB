import numpy as np

ETIQUETA = "rod_head"

CONFIG_LABEL_STUDIO = f"""<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <RectangleLabels name="label" toName="image">
    <Label value="{ETIQUETA}" background="#e34948"/>
  </RectangleLabels>
</View>
"""

SEMILLAS_MINIMAS = 10
FOTOS_POR_SEMILLA = 4.5

# Vuelos de CAm-24 que se anotan, con el motivo de cada uno. Cada vuelo son dos tomas, una por lado.
VUELOS_CAM24 = {
    "lluvia medida, 0,10 mm": ("20261008_170505", "20261008_170652"),
    "lluvia medida, 0,49 mm": ("20261012_140517", "20261012_140704"),
    "lluvia medida, 2,9 a 3,3 mm": ("20261012_170734", "20261012_170923"),
    "mañana despejada": ("20261012_082039", "20261012_082227"),
    "mucho sol al mediodía": ("20261011_140503", "20261011_140651"),
    "sol bajo a la tarde": ("20261011_170517", "20261011_170705"),
    "nublado muy oscuro": ("20261015_080522", "20261015_080710"),
    "mañana siguiente a la lluvia, con el suelo mojado": ("20261013_080500", "20261013_080648"),
    "nublado con mucha radiación": ("20261010_110508", "20261010_110656"),
}


def elegir_semillas(g):
    """Fotos de una toma que se anotan a mano: repartidas parejas en la fase, con la primera y la ultima."""
    g = g.sort_values("fase")
    n = min(len(g), max(SEMILLAS_MINIMAS, round(len(g) / FOTOS_POR_SEMILLA)))
    return g.iloc[np.unique(np.round(np.linspace(0, len(g) - 1, n)).astype(int))]


def _ruta_label_studio(imagen):
    relativa = imagen.split("/capturas/", 1)[1]
    return f"/data/local-files/?d=capturas/{relativa}"


def tarea(r):
    """Tarea de Label Studio para una foto, con la caja del modelo viejo como sugerencia si la hay."""
    t = {"data": {"image": _ruta_label_studio(r["imagen"]), "pozo": r["pozo"], "toma": r["toma_id"]}}
    if r["yolo_conf"] == r["yolo_conf"]:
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
