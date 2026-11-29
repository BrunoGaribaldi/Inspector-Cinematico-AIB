"""Predicciones del detector y las cuentas para evaluarlo. Las decisiones estan explicadas en 04_evaluacion.ipynb.

    python -m src.notebooks.evaluacion --pesos models/corridas/yolo26m_1536_b6/weights/best.pt --imgsz 1536 --conjunto val

El conjunto es train, val o test del split, o cam24: las 18 tomas de CAm-24 anotadas aparte, que no entran en el split.
val_v2 es el val del modelo nuevo y nuevas_v2 son las fotos que se sacaron para el modelo nuevo de los pozos que el
MVP no conocía. test_nuevo son las fotos de los videos de noviembre que no usaron ni el MVP ni el v2, val_v3 es el val
de la versión 3 y test_v3 son los videos del 28/11 con los que se prueba la versión 3 (07_modelo_nuevo.ipynb).
Guarda en models/predicciones/ dos archivos: una fila por caja predicha, con el centro y el tamano como fraccion
de la foto igual que cajas.csv, y el mAP50 y el mAP50-95 que da la validacion de Ultralytics sobre el mismo conjunto.
Predecir necesita el entorno de requirements-entrenamiento.txt, el mismo del entrenamiento: con otra version de
Ultralytics las cajas cambian un poco y el mAP50-95 se mueve hasta 0,03. Las cuentas no lo necesitan.
"""
import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.notebooks import anotacion, config, datos

PREDICCIONES = config.RAIZ / "models" / "predicciones"
CONJUNTOS = ["train", "val", "test", "cam24", "val_v2", "nuevas_v2", "test_nuevo", "val_v3", "test_v3"]
CONJUNTOS_V2 = ("val_v2", "nuevas_v2")
# Los conjuntos que no salen del split del MVP, y el archivo de cajas de cada uno
CAJAS_APARTE = {"cam24": config.CAJAS, "val_v2": config.CAJAS_V2, "nuevas_v2": config.CAJAS_V2,
                "test_nuevo": config.CAJAS_TEST, "val_v3": config.CAJAS_V3, "test_v3": config.CAJAS_TEST_V3}
# Como la validacion de YOLO: se guardan casi todas las cajas, para poder recorrer cualquier umbral despues
CONF_MINIMA = 0.001
UMBRAL_IOU = 0.5
ALTO_SOBRE_ANCHO = 9 / 16  # todas las fotos son 3840x2160 o 1920x1080


def fotos_del_conjunto(conjunto):
    """Las fotos del alcance limpio que el split pone en `conjunto`, o las de CAm-24 que se anotaron, o las de los
    conjuntos del modelo nuevo."""
    if conjunto in ("test_nuevo", "val_v3", "test_v3"):
        from src.notebooks import modelo_nuevo
        if conjunto == "test_nuevo":
            return modelo_nuevo.fotos_test()
        if conjunto == "test_v3":
            return modelo_nuevo.fotos_test("v3")
        f = modelo_nuevo.fotos("v3")
        return f[f["conjunto"] == "val"]
    if conjunto in CONJUNTOS_V2:
        from src.notebooks import modelo_nuevo
        f = modelo_nuevo.fotos()
        if conjunto == "nuevas_v2":
            return f[f["imagen"].str.contains("/nuevos videos/capturas/", regex=False)]
        return f[f["conjunto"] == "val"]
    d = datos.corregir_manifiesto(datos.cargar_manifiesto())
    if conjunto == "cam24":
        inicios = {inicio for par in anotacion.VUELOS_CAM24.values() for inicio in par}
        c = d[(d["pozo"] == datos.POZO_ILUMINACION) & d["vista"].isin(datos.VISTAS_LATERALES)]
        return c[c["toma_id"].str.extract(r"_(\d{8}_\d{6})_")[0].isin(inicios)]
    a, _ = datos.filtrar_alcance(d)
    a, _ = datos.limpiar_alcance(d, a)
    split = pd.read_csv(config.PROCESADOS / "split.csv", index_col="pozo")["conjunto"]
    return a[a["pozo"].map(split) == conjunto]


def predecir(pesos, imgsz, conjunto, lote=4, media_precision=False):
    from ultralytics import YOLO  # solo hace falta en la maquina donde se predice

    fotos = fotos_del_conjunto(conjunto)
    modelo = YOLO(pesos)
    filas = []
    # Se pasan de a pocas fotos: con una lista, Ultralytics abre todas antes de predecir, y 900 fotos 4K son unos 22 GB
    for inicio in range(0, len(fotos), lote):
        parte = fotos.iloc[inicio:inicio + lote]
        for imagen, r in zip(parte["imagen"], modelo.predict(parte["ruta"].tolist(), imgsz=imgsz, conf=CONF_MINIMA, half=media_precision, verbose=False)):
            for (cx, cy, w, h), conf in zip(r.boxes.xywhn.tolist(), r.boxes.conf.tolist()):
                filas.append({"imagen": imagen, "conf": conf, "cx": cx, "cy": cy, "w": w, "h": h})
    return pd.DataFrame(filas, columns=["imagen", "conf", "cx", "cy", "w", "h"]).round(6)


def validar_con_yolo(pesos, imgsz, conjunto, lote=4, media_precision=False):
    """mAP50 y mAP50-95 con la validacion de Ultralytics, la misma que corre al final de cada epoca.

    El dataset en formato YOLO y lo que escribe la validacion van a una carpeta temporal que se borra al terminar.
    """
    from ultralytics import YOLO

    from src.notebooks import entrenamiento

    with tempfile.TemporaryDirectory() as carpeta:
        if conjunto in CAJAS_APARTE:
            yaml, conjunto = armar_cam24(carpeta, conjunto), "val"
        else:
            yaml = entrenamiento.armar_dataset(carpeta)
        m = YOLO(pesos).val(data=str(yaml), imgsz=imgsz, batch=lote, workers=2, split=conjunto, half=media_precision, plots=False,
                            verbose=False, project=carpeta, name="validacion")
        return {"mAP50": m.box.map50, "mAP50-95": m.box.map}


def armar_cam24(destino, conjunto="cam24"):
    """CAm-24, o un conjunto del modelo nuevo, en el formato de YOLO como si fuera validacion. Una foto sin caja lleva
    la etiqueta vacia (foto de fondo)."""
    from src.notebooks import entrenamiento

    destino = Path(destino)
    cajas = datos.cargar_cajas(CAJAS_APARTE[conjunto])
    por_foto = {imagen: g for imagen, g in cajas.groupby("imagen")}
    (destino / "images" / "val").mkdir(parents=True)
    (destino / "labels" / "val").mkdir(parents=True)
    for r in fotos_del_conjunto(conjunto).itertuples():
        nombre = Path(r.ruta).name
        (destino / "images" / "val" / nombre).symlink_to(r.ruta)
        lineas = entrenamiento.lineas_de_etiqueta(por_foto[r.imagen]) if r.imagen in por_foto else []
        (destino / "labels" / "val" / f"{Path(nombre).stem}.txt").write_text("".join(f"{x}\n" for x in lineas), encoding="utf-8")
    yaml = destino / "data.yaml"
    yaml.write_text(f"path: {destino.resolve()}\ntrain: images/val\nval: images/val\nnames:\n  0: {anotacion.ETIQUETA}\n", encoding="utf-8")
    return yaml


def _corrida(pesos):
    return Path(pesos).resolve().parents[1].name


def iou(caja, cajas):
    """Interseccion sobre union entre una caja y varias, todas como (cx, cy, w, h)."""
    cajas = np.atleast_2d(cajas)
    ancho = np.minimum(caja[0] + caja[2] / 2, cajas[:, 0] + cajas[:, 2] / 2) - np.maximum(caja[0] - caja[2] / 2, cajas[:, 0] - cajas[:, 2] / 2)
    alto = np.minimum(caja[1] + caja[3] / 2, cajas[:, 1] + cajas[:, 3] / 2) - np.maximum(caja[1] - caja[3] / 2, cajas[:, 1] - cajas[:, 3] / 2)
    interseccion = np.clip(ancho, 0, None) * np.clip(alto, 0, None)
    return interseccion / (caja[2] * caja[3] + cajas[:, 2] * cajas[:, 3] - interseccion)


def emparejar(reales, predichas, umbral_iou=UMBRAL_IOU):
    """Marca cada caja predicha como verdadero positivo (tp=True) o falso positivo.

    En cada foto las predichas se recorren de mas a menos confiable, y cada una se queda con la caja real
    todavia libre que mas se le superpone. Si la superposicion llega a `umbral_iou` es un acierto y esa caja
    real ya no se puede usar: una segunda caja sobre el mismo yugo es un falso positivo.
    """
    por_foto = {imagen: g[["cx", "cy", "w", "h"]].to_numpy() for imagen, g in reales.groupby("imagen")}
    p = predichas.sort_values("conf", ascending=False, kind="stable")
    tp = np.zeros(len(p), dtype=bool)
    posicion = {indice: i for i, indice in enumerate(p.index)}
    for imagen, g in p.groupby("imagen", sort=False):
        r = por_foto.get(imagen, np.empty((0, 4)))
        libre = np.ones(len(r), dtype=bool)
        for indice, caja in zip(g.index, g[["cx", "cy", "w", "h"]].to_numpy()):
            if not libre.any():
                break
            superposicion = np.where(libre, iou(caja, r), -1)
            mejor = superposicion.argmax()
            if superposicion[mejor] >= umbral_iou:
                tp[posicion[indice]] = True
                libre[mejor] = False
    return p.assign(tp=tp)


def curva_pr(emparejadas, total_reales):
    """Precision y recall a medida que se baja el umbral de confianza, una caja a la vez."""
    e = emparejadas.sort_values("conf", ascending=False, kind="stable")
    tp = e["tp"].cumsum().to_numpy()
    fp = (~e["tp"]).cumsum().to_numpy()
    return pd.DataFrame({"conf": e["conf"].to_numpy(), "precision": tp / (tp + fp), "recall": tp / total_reales})


def f_beta(precision, recall, beta=1.0):
    if precision + recall == 0:
        return 0.0
    return (1 + beta ** 2) * precision * recall / (beta ** 2 * precision + recall)


def metricas(emparejadas, total_reales, umbral):
    """Las cuentas de clase con un umbral de confianza fijo. En deteccion no hay verdaderos negativos."""
    e = emparejadas[emparejadas["conf"] >= umbral]
    tp = int(e["tp"].sum())
    fp = len(e) - tp
    fn = total_reales - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / total_reales
    return {"TP": tp, "FP": fp, "FN": fn, "precision": precision, "recall": recall,
            "F1": f_beta(precision, recall, 1), "F0.5": f_beta(precision, recall, 0.5)}


def por_foto(reales, predichas, umbral=0.0):
    """Que pasa en cada foto con la caja mas confiable que supera `umbral`. Pensado para una caja real por foto.

    resultado: 'acierto' si se superpone con la real al menos UMBRAL_IOU, 'otro lugar' si no, y 'sin caja' si
    ninguna supera el umbral. error_centro es la distancia entre los centros, en anchos del yugo real.
    """
    assert not reales["imagen"].duplicated().any(), "por_foto espera una caja real por foto"
    p = predichas[predichas["conf"] >= umbral]
    mejor = p.sort_values("conf", ascending=False, kind="stable").drop_duplicates("imagen")
    cuantas = p.groupby("imagen").size()
    f = reales[["imagen", "cx", "cy", "w", "h"]].merge(mejor, on="imagen", how="left", suffixes=("", "_pred"))
    f["cajas"] = f["imagen"].map(cuantas).fillna(0).astype(int)
    f["iou"] = [iou(r[["cx", "cy", "w", "h"]].to_numpy(float), r[["cx_pred", "cy_pred", "w_pred", "h_pred"]].to_numpy(float))[0]
                if r["cajas"] else np.nan for _, r in f.iterrows()]
    f["error_centro"] = np.hypot(f["cx_pred"] - f["cx"], (f["cy_pred"] - f["cy"]) * ALTO_SOBRE_ANCHO) / f["w"]
    f["resultado"] = np.select([f["cajas"] == 0, f["iou"] >= UMBRAL_IOU], ["sin caja", "acierto"], "otro lugar")
    return f


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Guarda las predicciones del detector sobre un conjunto del split.")
    parser.add_argument("--pesos", required=True)
    parser.add_argument("--imgsz", type=int, nargs="+", required=True, help="un lado, o alto y ancho para un .engine")
    parser.add_argument("--conjunto", choices=CONJUNTOS, required=True)
    parser.add_argument("--fp16", action="store_true", help="media precision, como se usaria en video para ir en tiempo real")
    args = parser.parse_args()
    PREDICCIONES.mkdir(parents=True, exist_ok=True)
    tensorrt = Path(args.pesos).suffix == ".engine"  # exportado a TensorRT en fp16: la precision ya viene del archivo
    imgsz = args.imgsz[0] if len(args.imgsz) == 1 else args.imgsz
    salida = PREDICCIONES / f"{_corrida(args.pesos)}_{args.conjunto}{'_fp16' if args.fp16 else ''}{'_tensorrt' if tensorrt else ''}"
    lote = 1 if tensorrt else 4  # el .engine se exporta para una foto por vez
    predecir(args.pesos, imgsz, args.conjunto, lote=lote, media_precision=args.fp16).to_csv(f"{salida}.csv", index=False)
    if tensorrt:
        # La validacion de YOLO arma imagenes cuadradas de imgsz, y el .engine esta exportado para un tamano fijo de 16:9
        print(f"guardado: {salida}.csv")
    else:
        pd.DataFrame([validar_con_yolo(args.pesos, imgsz, args.conjunto, lote=lote, media_precision=args.fp16)]).round(4).to_csv(f"{salida}_yolo.csv", index=False)
        print(f"guardado: {salida}.csv y {salida}_yolo.csv")
