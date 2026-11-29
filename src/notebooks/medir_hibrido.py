"""Mediciones del detector híbrido que usa 08_hibrido.ipynb.

    python -m src.notebooks.medir_hibrido plantilla --video VIDEO_4K.mp4
    python -m src.notebooks.medir_hibrido velocidad --video VIDEO_4K.mp4
    python -m src.notebooks.medir_hibrido val --conjunto val_v3 --umbrales 0.3 0.5 0.77
    python -m src.notebooks.medir_hibrido test --umbral-yolo 0.77 --umbral-semilla 0.77

Corre en el entorno del worker (requirements-entrenamiento.txt), porque usa YOLO. Por defecto usa la versión 3, que es
el modelo final (07_modelo_nuevo.ipynb).

- plantilla: cuánto tarda cv2.matchTemplate en la CPU, en la GPU con OpenCL y en la GPU con PyTorch, buscando en una
  zona chica alrededor del yugo y en el cuadro entero, y si las tres formas encuentran lo mismo. Guarda
  docs/medidas/plantilla.csv.
- velocidad: milisegundos por cuadro de YOLO en todos los cuadros y del híbrido, con GPU y sin GPU, contando la lectura
  del video. Sin GPU, YOLO en todos los cuadros se mide en CUADROS_CPU cuadros porque tarda casi un segundo cada uno.
  Guarda docs/medidas/velocidad_hibrido.csv.
- val: corre el híbrido sobre los videos de las tomas de val que tienen cajas a mano, con varios umbrales de semilla,
  y guarda la fila de la tabla del híbrido en el cuadro de cada foto anotada. YOLO corre una sola vez por video y lo
  que da se reusa en los demás umbrales. Guarda models/predicciones/hibrido_<corrida>_<conjunto>.csv.
- test: en los videos del test de la versión 3, la posición del yugo en el cuadro de cada foto anotada a mano con cuatro
  formas: YOLO en todos los cuadros, YOLO en todos los cuadros interpolando los huecos, YOLO en 1 de cada PASO_YOLO
  cuadros interpolando el resto, y el híbrido. Guarda models/predicciones/video_<corrida>_<conjunto>.csv.
"""
import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.notebooks import config, datos, evaluacion

PESOS_V3 = config.RAIZ / "models" / "corridas" / "yolo26m_1536_b6_v3" / "weights" / "best.pt"
MEDIDAS = config.RAIZ / "docs" / "medidas"
CUADROS_GPU = 600
CUADROS_CPU = 40
REPETICIONES = 30
DESFASE = (-5, 65)  # el cuadro de una foto está entre cuadro_n - 5 y cuadro_n + 65 (el manifiesto viene corrido)
DIFERENCIA_MAXIMA = 4  # diferencia media de gris, de 0 a 255, para dar por bueno el cuadro de una foto


def ruta_del_video(video):
    """El manifiesto guarda la ruta del video en la máquina donde se registraron las fotos. Devuelve esa ruta si el
    video está en esta máquina, o None."""
    return str(video) if os.path.exists(str(video)) else None


class DetectorConMemoria:
    """Envuelve un detector y guarda lo que da en cada llamada, para repetir un video sin volver a correr YOLO.

    El híbrido llama al detector siempre en el mismo orden (un cuadro de cada PASO_YOLO), así que la llamada número k
    de un video es siempre el mismo cuadro. `video(nombre)` se llama antes de cada pasada.
    """

    def __init__(self, detector):
        self.detector, self.descripcion = detector, detector.descripcion
        self.guardado, self.actual, self.k = {}, None, 0

    def video(self, nombre):
        self.actual, self.k = self.guardado.setdefault(nombre, []), 0

    def mejor_caja(self, cuadro):
        if self.k == len(self.actual):
            self.actual.append(self.detector.mejor_caja(cuadro))
        resultado = self.actual[self.k]
        self.k += 1
        return resultado


def _chico(gris):
    return cv2.resize(gris, (480, 270), interpolation=cv2.INTER_AREA).astype(np.int16)


def emparejar_fotos(video, fotos):
    """Para cada foto, el cuadro del video que más se le parece, buscando cerca de su cuadro_n.

    Devuelve {imagen: (cuadro, diferencia media de gris)}.
    """
    referencia = {r.imagen: _chico(cv2.imread(r.ruta, cv2.IMREAD_GRAYSCALE)) for r in fotos.itertuples()}
    ventana = {r.imagen: (int(r.cuadro_n) + DESFASE[0], int(r.cuadro_n) + DESFASE[1]) for r in fotos.itertuples()}
    mejor = {k: (None, np.inf) for k in referencia}
    cap, fin, i = cv2.VideoCapture(video), max(b for _, b in ventana.values()), 0
    while i <= fin and cap.grab():
        cerca = [k for k, (a, b) in ventana.items() if a <= i <= b]
        if cerca:
            _, cuadro = cap.retrieve()
            chico = _chico(cv2.cvtColor(cuadro, cv2.COLOR_BGR2GRAY))
            for k in cerca:
                d = float(np.abs(chico - referencia[k]).mean())
                if d < mejor[k][1]:
                    mejor[k] = (i, d)
        i += 1
    cap.release()
    return mejor


def fotos_a_mano(conjunto):
    """Las fotos del conjunto con caja dibujada a mano, con la ruta de su video en esta máquina. Se usan solo las de
    mano porque las propagadas salen de cv2.matchTemplate, igual que el seguimiento del híbrido."""
    fotos = evaluacion.fotos_del_conjunto(conjunto)
    cajas = datos.cargar_cajas(evaluacion.CAJAS_APARTE[conjunto])
    fotos = fotos[fotos.imagen.isin(cajas[cajas.origen == "humana"].imagen)].assign(v=lambda f: f.video.map(ruta_del_video))
    assert fotos.v.notna().all(), "faltan videos"
    return fotos


def _corrida(pesos):
    return Path(pesos).resolve().parents[1].name


def val(pesos, umbrales, conjunto):
    from src.hibrido import detectar
    from src.hibrido.yolo import DetectorYolo

    fotos = fotos_a_mano(conjunto)
    detector = DetectorConMemoria(DetectorYolo(pesos))
    filas, inicio = [], time.perf_counter()
    for n, (video, g) in enumerate(fotos.groupby("v"), 1):
        cuadro = emparejar_fotos(video, g)
        for umbral in umbrales:
            detector.video(video)
            tabla, d = detectar(video, umbral=umbral, detector=detector)
            for r in g.itertuples():
                k, dif = cuadro[r.imagen]
                fila = tabla.iloc[k].to_dict() if k is not None and dif <= DIFERENCIA_MAXIMA else {}
                filas.append({"umbral": umbral, "imagen": r.imagen, "toma_id": r.toma_id, "pozo": r.pozo,
                              "diferencia": dif, "ancho": d["ancho"], "alto": d["alto"], **fila})
        print(f"[{n}/{fotos.v.nunique()}] {Path(video).name} {len(g)} fotos, {time.perf_counter() - inicio:.0f} s", flush=True)
    salida = config.RAIZ / "models" / "predicciones" / f"hibrido_{_corrida(pesos)}_{conjunto}.csv"
    pd.DataFrame(filas).to_csv(salida, index=False)
    print("guardado:", salida)


class DetectorDeTabla:
    """Le da al híbrido lo que YOLO ya dio en cada cuadro, en el mismo orden en que lo pide (un cuadro de cada PASO_YOLO),
    así YOLO corre una sola vez por video."""

    def __init__(self, por_cuadro, paso, descripcion):
        self.por_cuadro, self.paso, self.descripcion, self.k = por_cuadro, paso, descripcion, 0

    def mejor_caja(self, cuadro):
        resultado = self.por_cuadro[self.k * self.paso]
        self.k += 1
        return resultado


def interpolar(cajas, k):
    """La caja del cuadro k interpolando en línea recta entre las detecciones de antes y de después. `cajas` es
    {cuadro: (cx, cy, w, h)}. Sin detección de los dos lados devuelve None, no se extrapola."""
    if k in cajas:
        return cajas[k]
    antes = [j for j in cajas if j < k]
    despues = [j for j in cajas if j > k]
    if not antes or not despues:
        return None
    a, b = max(antes), min(despues)
    t = (k - a) / (b - a)
    return tuple(va + t * (vb - va) for va, vb in zip(cajas[a], cajas[b]))


def test(pesos, umbral_yolo, umbral_semilla, conjunto):
    from src.hibrido import detectar
    from src.hibrido import parametros as P
    from src.hibrido.yolo import DetectorYolo

    fotos = fotos_a_mano(conjunto)
    yolo = DetectorYolo(pesos)
    filas = []
    for n, (video, g) in enumerate(fotos.groupby("v"), 1):
        cuadro = emparejar_fotos(video, g)
        cap, por_cuadro = cv2.VideoCapture(video), []
        while True:
            ok, c = cap.read()
            if not ok:
                break
            por_cuadro.append(yolo.mejor_caja(c))
        cap.release()
        todos = {k: caja for k, (conf, caja) in enumerate(por_cuadro) if caja is not None and conf >= umbral_yolo}
        cada_paso = {k: caja for k, caja in todos.items() if k % P.PASO_YOLO == 0}
        tabla, d = detectar(video, umbral=umbral_semilla, detector=DetectorDeTabla(por_cuadro, P.PASO_YOLO, yolo.descripcion))
        for r in g.itertuples():
            k, dif = cuadro[r.imagen]
            if k is None or dif > DIFERENCIA_MAXIMA:
                continue
            fila = tabla.iloc[k]
            hibrido = (fila.x, fila.y, fila.w, fila.h) if fila.estado in ("yolo", "plantilla") else None
            formas = {"YOLO en todos los cuadros": todos.get(k), "YOLO en todos los cuadros, interpolando": interpolar(todos, k),
                      f"YOLO en 1 de cada {P.PASO_YOLO} cuadros, interpolando": interpolar(cada_paso, k), "híbrido": hibrido}
            for forma, caja in formas.items():
                filas.append({"imagen": r.imagen, "toma_id": r.toma_id, "pozo": r.pozo, "cuadro": k, "diferencia": dif,
                              "ancho": d["ancho"], "alto": d["alto"], "forma": forma,
                              **dict(zip(["x", "y", "w", "h"], caja if caja is not None else [np.nan] * 4))})
        print(f"[{n}/{fotos.v.nunique()}] {Path(video).name} {len(por_cuadro)} cuadros, {len(g)} fotos", flush=True)
    salida = config.RAIZ / "models" / "predicciones" / f"video_{_corrida(pesos)}_{conjunto}.csv"
    pd.DataFrame(filas).to_csv(salida, index=False)
    print("guardado:", salida)


def _ncc_torch(zona, plantilla, fft):
    """TM_CCOEFF_NORMED en PyTorch, con FFT en el cuadro entero y convolución directa en una zona chica."""
    import torch
    import torch.nn.functional as F

    x = torch.from_numpy(zona).cuda().float()
    t = torch.from_numpy(plantilla.copy()).cuda().float()
    h, w = t.shape
    t = t - t.mean()
    x = x - x.mean()
    alto, ancho = x.shape[0] - h + 1, x.shape[1] - w + 1
    if fft:
        tam = (x.shape[0] + h, x.shape[1] + w)
        num = torch.fft.irfft2(torch.fft.rfft2(x, tam) * torch.conj(torch.fft.rfft2(t, tam)), tam)[:alto, :ancho]
    else:
        num = F.conv2d(x[None, None], t[None, None])[0, 0]
    integral = lambda a: F.pad(a.cumsum(0).cumsum(1), (1, 0, 1, 0))
    caja = lambda a: (lambda q: q[h:, w:] - q[:-h, w:] - q[h:, :-w] + q[:-h, :-w])(integral(a))
    d = x.double()
    var = (caja(d * d) - caja(d) ** 2 / (h * w)).float().clamp_min(1e-6)
    r = num / torch.sqrt(var * (t * t).sum())
    k = int(r.argmax())
    torch.cuda.synchronize()
    return float(r.flatten()[k]), (k % ancho, k // ancho)


def plantilla(video, pesos):
    from src.hibrido import parametros as P
    from src.hibrido.yolo import DetectorYolo

    cap = cv2.VideoCapture(video)
    cuadros = [cap.read()[1] for _ in range(REPETICIONES + 5)]
    conf, caja = DetectorYolo(pesos).mejor_caja(cuadros[0])
    assert caja is not None, "YOLO no encontró el yugo en el primer cuadro"
    grises = [cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in cuadros]
    cx, cy, w, h = (int(round(v)) for v in caja)
    t = grises[0][cy - h // 2:cy - h // 2 + h, cx - w // 2:cx - w // 2 + w]
    zonas = {"zona chica": [g[cy - h // 2 - P.MARGEN_Y:cy + h // 2 + P.MARGEN_Y, cx - w // 2 - P.MARGEN_X:cx + w // 2 + P.MARGEN_X]
                            for g in grises],
             "cuadro entero": grises}
    ocl = cv2.UMat(t)
    metodos = {"CPU": lambda z, fft: cv2.minMaxLoc(cv2.matchTemplate(z, t, cv2.TM_CCOEFF_NORMED)),
               "GPU con OpenCL": lambda z, fft: cv2.minMaxLoc(cv2.matchTemplate(cv2.UMat(z), ocl, cv2.TM_CCOEFF_NORMED))}
    try:
        import torch
        if torch.cuda.is_available():
            metodos["GPU con PyTorch"] = lambda z, fft: _ncc_torch(z, t, fft)
    except ImportError:
        pass
    cv2.ocl.setUseOpenCL(True)
    filas = []
    for zona, imgs in zonas.items():
        for nombre, f in metodos.items():
            fft = zona == "cuadro entero"
            for z in imgs[:5]:
                f(z, fft)  # las primeras pasadas son más lentas
            ms = []
            for z in imgs[5:]:
                a = time.perf_counter()
                r = f(z, fft)
                ms.append(1000 * (time.perf_counter() - a))
            puntaje, (x, y) = (r[1], r[3]) if nombre != "GPU con PyTorch" else r
            filas.append({"zona": zona, "alto": imgs[0].shape[0], "ancho": imgs[0].shape[1], "metodo": nombre,
                          "ms_mediana": np.median(ms), "ms_p95": np.percentile(ms, 95), "puntaje": puntaje, "x": x, "y": y})
            print(filas[-1], flush=True)
    filas.append({"zona": "plantilla", "alto": h, "ancho": w, "metodo": "YOLO", "puntaje": conf})
    pd.DataFrame(filas).round(4).to_csv(MEDIDAS / "plantilla.csv", index=False)


def velocidad(video, pesos):
    import torch

    from src.hibrido import detectar
    from src.hibrido.yolo import DetectorYolo
    from src.notebooks.medir_velocidad import nombre_dispositivo

    filas = []
    for dispositivo, cuadros in (("gpu", CUADROS_GPU), ("cpu", CUADROS_CPU)):
        detector = DetectorYolo(pesos, dispositivo=dispositivo)
        nombre = nombre_dispositivo(0 if dispositivo == "gpu" else "cpu")
        cap = cv2.VideoCapture(video)
        detector.mejor_caja(cap.read()[1])  # calentar
        a = time.perf_counter()
        for _ in range(cuadros):
            ok, c = cap.read()
            detector.mejor_caja(c)
        filas.append({"dispositivo": nombre, "forma": "YOLO en todos los cuadros", "cuadros": cuadros,
                      "ms_por_cuadro": 1000 * (time.perf_counter() - a) / cuadros})
        print(filas[-1], flush=True)
        tabla, d = detectar(video, detector=detector)
        filas.append({"dispositivo": nombre, "forma": "híbrido", "cuadros": d["cuadros"],
                      "ms_por_cuadro": 1000 * d["segundos"] / d["cuadros"]})
        print(filas[-1], flush=True)
        if dispositivo == "gpu":
            torch.cuda.empty_cache()
    pd.DataFrame(filas).round(2).to_csv(MEDIDAS / "velocidad_hibrido.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mediciones del detector híbrido.")
    parser.add_argument("medicion", choices=["plantilla", "velocidad", "val", "test"])
    parser.add_argument("--video")
    parser.add_argument("--pesos", default=str(PESOS_V3))
    parser.add_argument("--conjunto", default=None, help="val: val_v3 por defecto. test: test_v3 por defecto")
    parser.add_argument("--umbrales", type=float, nargs="+", default=[0.3, 0.5, 0.77], help="val: umbrales de semilla")
    parser.add_argument("--umbral-yolo", type=float, default=0.77, help="test: el umbral del modelo")
    parser.add_argument("--umbral-semilla", type=float, default=0.77, help="test: el elegido en val")
    args = parser.parse_args()
    if args.medicion == "val":
        val(args.pesos, args.umbrales, args.conjunto or "val_v3")
    elif args.medicion == "test":
        test(args.pesos, args.umbral_yolo, args.umbral_semilla, args.conjunto or "test_v3")
    elif args.medicion == "plantilla":
        plantilla(args.video, args.pesos)
    else:
        velocidad(args.video, args.pesos)
