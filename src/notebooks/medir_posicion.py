"""Cuánto mejora la aceleración con la posición fina, para 09_sistema.ipynb (sección 4).

    python -m src.notebooks.medir_posicion CARPETA_CON_VIDEOS [...]

Un equipo que trabaja parejo hace casi lo mismo en cada vuelta, así que lo que cambia de una vuelta a la siguiente en el
mismo video es, sobre todo, error de medición. Para cada video se calcula la aceleración de tres formas y se compara cada
instante con el mismo instante de la vuelta siguiente (la raíz del promedio de las diferencias al cuadrado):

- resta: la posición del híbrido, derivada restando cuadros vecinos, que es como se hacía antes.
- polinomio: la misma posición, con la derivada del polinomio que la suaviza.
- fina: la posición fina (src/pipeline/posicion.py), con la derivada del polinomio.

El resultado va en porcentaje de la aceleración que tendría ese equipo si se moviera como un seno, media carrera por la
frecuencia al cuadrado, para poder juntar pozos de tamaños y velocidades distintas. Un video donde no se repite por lo menos
media vuelta queda en la tabla sin esos números.

Corre en el entorno del worker, porque usa YOLO. Guarda docs/medidas/posicion.csv, con una fila por video, y con --series
también la tabla de cada video, para dibujar las figuras sin volver a leerlos.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from src.notebooks import config
from src.pipeline.metricas import VENTANA_SUAVIZADO_S, calcular_metricas

MEDIDAS = config.RAIZ / "docs" / "medidas"
MINIMO_S = 20  # un video más corto no llega a repetir media vuelta
REPETIDO = 0.5  # parte de una vuelta que se tiene que ver dos veces


def como_antes(t, y):
    """La aceleración como se calculaba antes: suavizar, y restar dos veces cuadros vecinos."""
    suave = savgol_filter(y, max(5, int(VENTANA_SUAVIZADO_S / np.median(np.diff(t))) | 1), 3)
    return np.gradient(np.gradient(-suave, t), t)


def entre_vueltas(t, valores, periodo):
    """Cuánto cambia la curva de una vuelta a la siguiente. NaN si no se repite por lo menos media vuelta."""
    dentro = t + periodo <= t[-1]
    if dentro.sum() * np.median(np.diff(t)) < REPETIDO * periodo:
        return np.nan
    return float(np.sqrt(np.mean((np.interp(t[dentro] + periodo, t, valores) - valores[dentro]) ** 2)))


def comparar(tabla):
    """Las medidas del video y lo que difieren dos vueltas con cada forma, a partir de la tabla de leer_posiciones."""
    t, y, alto, camara, fina = (tabla[c].to_numpy(float) for c in ("t", "y", "h", "camara_y", "y_fina"))
    antes, ahora = calcular_metricas(t, y, alto, camara), calcular_metricas(t, y, alto, camara, fina)
    fila = {"spm": antes["spm"], "carrera_px": antes["carrera_px"], "veredicto": antes["veredicto"]}
    if antes["spm"] and antes["carrera_px"]:
        periodo = 60 / antes["spm"]
        tipica = antes["carrera_px"] / 2 * (2 * np.pi / periodo) ** 2
        # las series ya vienen sin las puntas del video, donde la ventana del suavizado no está completa
        ts, hay = np.array(ahora["series"]["t"]), ~np.isnan(y)
        formas = {"resta": np.interp(ts, t, como_antes(t, np.interp(t, t[hay], y[hay]))),
                  "polinomio": np.array(antes["series"]["aceleracion"]), "fina": np.array(ahora["series"]["aceleracion"])}
        fila.update({f"{forma}_pct": 100 * entre_vueltas(ts, v, periodo) / tipica for forma, v in formas.items()})
    return fila


def medir_video(video, detector):
    from src.pipeline.deteccion import leer_posiciones
    p = leer_posiciones(video, detector)
    datos, n = p["posicion"], len(p["t"])
    return {"cuadros": n, "metodo": datos["metodo"], "camara": datos.get("camara"), "camara_px": datos.get("camara_px"),
            "recortes": len(datos.get("referencias", [])), "puntos": datos.get("puntos"),
            "desacuerdo_px": datos.get("desacuerdo_px"), **comparar(p["tabla"])}, p["tabla"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("carpetas", nargs="+", type=Path)
    parser.add_argument("--series", type=Path, help="dónde guardar la tabla de cada video")
    parser.add_argument("--salida", type=Path, default=MEDIDAS / "posicion.csv")
    args = parser.parse_args()

    import cv2

    from src.pipeline.deteccion import cargar_modelo
    detector, filas = cargar_modelo(), []
    for video in sorted(v for c in args.carpetas for v in c.rglob("*.mp4")):
        cap = cv2.VideoCapture(str(video))
        dura = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(1, cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        if dura < MINIMO_S:
            continue
        fila, tabla = medir_video(video, detector)
        # …/<pozo>/<momento del día>/<video>.mp4
        filas.append({"pozo": video.parents[1].name, "video": video.name, **fila})
        if args.series:
            args.series.mkdir(parents=True, exist_ok=True)
            tabla.to_csv(args.series / f"{video.stem}.csv", index=False)
        pd.DataFrame(filas).round(3).to_csv(args.salida, index=False)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in filas[-1].items()}, flush=True)


if __name__ == "__main__":
    main()
