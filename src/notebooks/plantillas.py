"""Detector de yugo sin aprendizaje: busca en la foto recortes de yugos de train (plantillas) con cv2.matchTemplate.

    python -m src.notebooks.plantillas elegir
    python -m src.notebooks.plantillas buscar --conjunto val
    python -m src.notebooks.plantillas predecir --conjunto test
    python -m src.notebooks.plantillas mismo-equipo

elegir guarda en data/processed/plantillas.csv una plantilla por toma de train. buscar es para el ajuste: en cada foto
guarda el mejor puntaje de cada plantilla en cada escala, variante y margen, y despues cualquier combinacion se arma
sin volver a buscar. predecir corre la configuracion CONGELADA (o la que se pase con --variante, --margen, --escalas y
--por-pozo) y guarda la mejor caja de cada foto en models/predicciones/, con las mismas columnas que las predicciones
de YOLO. mismo-equipo es la prueba con plantillas de CAm-24 buscadas en las demas fotos de CAm-24. Las decisiones
estan explicadas en 05_opencv.ipynb.
"""
import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from src.notebooks import config, datos, evaluacion

PLANTILLAS = config.PROCESADOS / "plantillas.csv"
AJUSTE = config.RAIZ / "models" / "ajuste_plantillas"
# Prueba con plantillas del mismo equipo (05_opencv.ipynb, parte 3): una por toma de CAm-24 y sus puntajes
PLANTILLAS_CAM24 = config.PROCESADOS / "plantillas_cam24.csv"
MISMO_EQUIPO = AJUSTE / "puntajes_mismo_equipo.csv.gz"
ANCHO_TRABAJO = 1920  # las fotos se achican a este ancho antes de buscar, sea cual sea su resolucion
VARIANTES = ["color", "gris", "clahe", "sobel"]
ESCALAS = (0.72, 0.85, 1.0, 1.18, 1.39)  # tamano de la plantilla relativo al suyo: cada paso es un 18 % mas
JUEGOS_DE_ESCALAS = {1: (1.0,), 3: (0.85, 1.0, 1.18), 5: ESCALAS}
MARGENES = (0.0, 0.25, 0.5, 1.0)  # cuanto se agranda el recorte de cada lado, como fraccion del lado del yugo
POR_POZO = (1, 2, 4)  # cuantas plantillas de cada pozo se usan como maximo; ningun pozo de train tiene mas de 4 tomas
FOTOS_POR_TOMA = 10  # en el ajuste se usa una muestra de val repartida a lo largo de la carrera
UMBRALES = np.round(np.arange(0.05, 0.96, 0.01), 2)  # los mismos que con YOLO en 04_evaluacion
# La configuracion elegida en el ajuste con validacion (05_opencv.ipynb, parte 2). Con esta se corren test y CAm-24.
CONGELADA = {"variante": "color", "margen": 0.25, "escalas": 3, "por_pozo": 2, "umbral": 0.77}
MIN_CONTRASTE = 0.1  # una ventana con menos desvio que esto por el de la plantilla no puede ser el yugo
LADO_CONTRASTE = 32  # px del cuadrado, alrededor del centro de la ventana, donde se mide ese desvio
COLUMNAS = ["imagen", "variante", "margen", "toma_plantilla", "escala", "puntaje", "cx", "cy", "w", "h"]


def ruta(imagen):
    return imagen.replace(config.PREFIJO_ORIGINAL, str(config.DATOS) + "/")


def achicar(foto, escala=1.0):
    """La foto a ANCHO_TRABAJO de ancho, por `escala`."""
    factor = escala * ANCHO_TRABAJO / foto.shape[1]
    return cv2.resize(foto, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)


def transformar(foto, variante):
    """La foto en BGR, ya achicada, como la ve cada variante."""
    if variante == "color":
        return foto
    gris = cv2.cvtColor(foto, cv2.COLOR_BGR2GRAY)
    if variante == "gris":
        return gris
    if variante == "clahe":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gris)
    if variante == "sobel":
        gx = cv2.Sobel(gris, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gris, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.GaussianBlur(cv2.magnitude(gx, gy), (5, 5), 0)
    raise ValueError(f"variante desconocida: {variante}")


def _en_pixeles(c, alto, ancho):
    """La caja (cx, cy, w, h como fraccion de la foto) en pixeles: x1, y1, x2, y2."""
    return (round((c.cx - c.w / 2) * ancho), round((c.cy - c.h / 2) * alto),
            round((c.cx + c.w / 2) * ancho), round((c.cy + c.h / 2) * alto))


def _gris(arr):
    return arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)


def candidatas(conjunto="train"):
    """Las cajas hechas a mano en fotos de `conjunto` que entran enteras en la foto aun con el margen mas grande.

    En las fotos con dos yugos (un equipo detras de otro) queda el mas grande, el del equipo de adelante.
    """
    fotos = evaluacion.fotos_del_conjunto(conjunto)
    cajas = datos.cargar_cajas()
    c = fotos.merge(cajas[cajas["origen"] == "humana"], on="imagen")
    c = c.sort_values("w", ascending=False, kind="stable").drop_duplicates("imagen")
    lado = 0.5 + max(MARGENES)
    entra = ((c["cx"] - lado * c["w"] >= 0) & (c["cx"] + lado * c["w"] <= 1)
             & (c["cy"] - lado * c["h"] >= 0) & (c["cy"] + lado * c["h"] <= 1))
    return c[entra]


def _nitidez(c):
    """Varianza del Laplaciano dentro de la caja, con la foto achicada como se va a usar."""
    gris = cv2.cvtColor(achicar(cv2.imread(ruta(c.imagen))), cv2.COLOR_BGR2GRAY)
    x1, y1, x2, y2 = _en_pixeles(c, *gris.shape)
    return cv2.Laplacian(gris[y1:y2, x1:x2], cv2.CV_64F).var()


def ordenar_tomas(g):
    """Numera las tomas de un pozo: la 1 es la mas antigua y cada siguiente es la que mas se diferencia de las ya
    elegidas, primero por franja y despues por lado. Si empatan, la mas antigua."""
    elegidas, resto = [], list(g.sort_values("toma_id").itertuples())
    while resto:
        franjas, vistas = {e.franja for e in elegidas}, {e.vista for e in elegidas}
        siguiente = max(resto, key=lambda t: (t.franja not in franjas, t.vista not in vistas))
        elegidas.append(siguiente)
        resto.remove(siguiente)
    return pd.Series(range(1, len(elegidas) + 1), index=[e.Index for e in elegidas])


def elegir_plantillas(conjunto="train", hilos=8):
    """Una plantilla por toma de `conjunto`: la caja hecha a mano mas nitida de la toma."""
    c = candidatas(conjunto).copy()
    with ThreadPoolExecutor(hilos) as ex:
        c["nitidez"] = list(ex.map(_nitidez, c.itertuples()))
    p = c.sort_values("nitidez", ascending=False, kind="stable").drop_duplicates("toma_id").sort_values("toma_id")
    p["orden"] = pd.concat([ordenar_tomas(g) for _, g in p.groupby("pozo")])
    columnas = ["toma_id", "pozo", "orden", "yacimiento", "tipo_yugo", "pintura_color", "franja", "vista",
                "imagen", "cx", "cy", "w", "h", "nitidez"]
    return p[columnas].sort_values(["pozo", "orden"]).reset_index(drop=True)


def cargar_plantillas(plantillas, variantes=VARIANTES, escalas=ESCALAS, margenes=MARGENES):
    """Los recortes listos para buscar: uno por plantilla, escala, variante y margen.

    Cada recorte se corta de su foto ya achicada y transformada, porque CLAHE depende de la imagen entera.
    caja es donde queda el yugo dentro del recorte (x, y, ancho, alto), en pixeles de trabajo.
    """
    recortes = []
    for p in plantillas.itertuples():
        original = cv2.imread(ruta(p.imagen))
        for escala in escalas:
            foto = achicar(original, escala)
            x1, y1, x2, y2 = _en_pixeles(p, *foto.shape[:2])
            for variante in variantes:
                t = transformar(foto, variante)
                for margen in margenes:
                    mx, my = round(margen * (x2 - x1)), round(margen * (y2 - y1))
                    arr = np.ascontiguousarray(t[y1 - my:y2 + my, x1 - mx:x2 + mx])
                    recortes.append({"toma_plantilla": p.toma_id, "escala": escala, "variante": variante, "margen": margen,
                                     "arr": arr, "caja": (mx, my, x2 - x1, y2 - y1), "desvio": float(_gris(arr).std())})
    return recortes


def varianza_local(t):
    """La varianza de la foto transformada en un cuadrado de LADO_CONTRASTE alrededor de cada pixel."""
    g = _gris(t).astype(np.float32)
    media = cv2.boxFilter(g, -1, (LADO_CONTRASTE, LADO_CONTRASTE))
    return cv2.boxFilter(g * g, -1, (LADO_CONTRASTE, LADO_CONTRASTE)) - media * media


def mapa_de_parecido(t, recorte, varianza=None):
    """El puntaje del recorte en cada posicion de la foto ya transformada: res[y, x] es la ventana con esquina en (x, y).

    En una zona lisa, como un cielo parejo, la correlacion normalizada divide por casi cero y puede dar cualquier
    cosa, hasta 1. Una ventana con menos de MIN_CONTRASTE del desvio de la plantilla no puede ser el yugo: vale 0.
    """
    if varianza is None:
        varianza = varianza_local(t)
    res = cv2.matchTemplate(t, recorte["arr"], cv2.TM_CCOEFF_NORMED)
    h, w = recorte["arr"].shape[:2]
    centro = varianza[h // 2:h // 2 + res.shape[0], w // 2:w // 2 + res.shape[1]]
    res[centro < (MIN_CONTRASTE * recorte["desvio"]) ** 2] = 0
    return res


def buscar_en_foto(foto, recortes):
    """El mejor lugar de cada recorte en la foto (BGR, sin achicar): su puntaje y la caja del yugo como fraccion."""
    foto = achicar(foto)
    alto, ancho = foto.shape[:2]
    filas = []
    for variante in dict.fromkeys(r["variante"] for r in recortes):
        t = transformar(foto, variante)
        varianza = varianza_local(t)
        for r in recortes:
            if r["variante"] != variante:
                continue
            _, puntaje, _, (x, y) = cv2.minMaxLoc(mapa_de_parecido(t, r, varianza))
            ox, oy, iw, ih = r["caja"]
            filas.append({"variante": variante, "margen": r["margen"], "toma_plantilla": r["toma_plantilla"],
                          "escala": r["escala"], "puntaje": float(puntaje), "cx": (x + ox + iw / 2) / ancho,
                          "cy": (y + oy + ih / 2) / alto, "w": iw / ancho, "h": ih / alto})
    return filas


_RECORTES = []


def _preparar_proceso(recortes):
    global _RECORTES
    cv2.setNumThreads(1)  # cada proceso busca en una foto distinta, asi que cada uno usa un solo nucleo
    _RECORTES = recortes


def _buscar(imagen):
    inicio = time.perf_counter()
    filas = buscar_en_foto(cv2.imread(ruta(imagen)), _RECORTES)
    segundos = time.perf_counter() - inicio
    return [{"imagen": imagen, **f} for f in filas], segundos


def buscar_en_fotos(imagenes, recortes, procesos=8):
    """buscar_en_foto en varias fotos a la vez, una por proceso. Devuelve las filas a medida que termina cada foto.

    Los procesos arrancan de cero (spawn). Copiados del principal (fork) pueden heredar los hilos de OpenCV a medio
    usar y quedarse trabados para siempre.
    """
    with ProcessPoolExecutor(procesos, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_preparar_proceso, initargs=(recortes,)) as ex:
        yield from ex.map(_buscar, imagenes)


def muestra_de_ajuste():
    """FOTOS_POR_TOMA fotos de cada toma de val, repartidas parejo a lo largo de la carrera."""
    v = evaluacion.fotos_del_conjunto("val")
    return pd.concat([g.sort_values("fase").iloc[np.unique(np.linspace(0, len(g) - 1, FOTOS_POR_TOMA).astype(int))]
                      for _, g in v.groupby("toma_id")])


def mejor_por_foto(puntajes, plantillas, variante, margen, escalas, por_pozo):
    """La caja de una configuracion: en cada foto, la coincidencia de mayor puntaje entre las plantillas y escalas que
    usa. Devuelve las columnas de las predicciones de YOLO, con el puntaje como confianza."""
    usadas = set(plantillas.loc[plantillas["orden"] <= por_pozo, "toma_id"])
    p = puntajes[(puntajes["variante"] == variante) & np.isclose(puntajes["margen"], margen)
                 & puntajes["escala"].round(2).isin(JUEGOS_DE_ESCALAS[escalas]) & puntajes["toma_plantilla"].isin(usadas)]
    mejor = p.sort_values("puntaje", ascending=False, kind="stable").drop_duplicates("imagen")
    return mejor.rename(columns={"puntaje": "conf"})[["imagen", "conf", "cx", "cy", "w", "h", "toma_plantilla", "escala"]]


def configuraciones():
    """Todas las combinaciones de perillas que se comparan en el ajuste."""
    return [{"variante": v, "margen": m, "escalas": e, "por_pozo": k}
            for v in VARIANTES for m in MARGENES for e in JUEGOS_DE_ESCALAS for k in POR_POZO]


def barrido(reales, predichas):
    """Precision, recall, F1 y F0,5 con cada umbral de UMBRALES, como con YOLO en 04_evaluacion."""
    e = evaluacion.emparejar(reales, predichas)
    return pd.DataFrame([evaluacion.metricas(e, len(reales), u) for u in UMBRALES], index=pd.Index(UMBRALES, name="umbral"))


def medir_ms_por_busqueda(imagenes, recortes, repeticiones=3):
    """Milisegundos por busqueda de cada variante con un solo hilo, como corre cada proceso. Incluye achicar y
    transformar la foto, repartido entre las busquedas. Se repite y se queda la vez mas rapida, para que no la
    cambie lo que este corriendo al mismo tiempo en la PC."""
    hilos = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        fotos = [cv2.imread(ruta(i)) for i in imagenes]
        tiempos = {}
        for variante in dict.fromkeys(r["variante"] for r in recortes):
            usados = [r for r in recortes if r["variante"] == variante]
            vueltas = []
            for _ in range(repeticiones):
                inicio = time.perf_counter()
                for foto in fotos:
                    buscar_en_foto(foto, usados)
                vueltas.append(time.perf_counter() - inicio)
            tiempos[variante] = 1000 * min(vueltas) / (len(fotos) * len(usados))
        return tiempos
    finally:
        cv2.setNumThreads(hilos)


def resumir(puntajes, plantillas, reales, ms_por_busqueda):
    """Una fila por configuracion: cuantas busquedas hace por foto, cuanto tarda, el acierto por foto y el umbral
    de mayor F0,5 con su precision y recall."""
    filas = []
    for c in configuraciones():
        predichas = mejor_por_foto(puntajes, plantillas, **c)
        f = evaluacion.por_foto(reales, predichas)
        b = barrido(reales, predichas)
        umbral = b["F0.5"].idxmax()
        busquedas = int((plantillas["orden"] <= c["por_pozo"]).sum()) * len(JUEGOS_DE_ESCALAS[c["escalas"]])
        filas.append({**c, "busquedas": busquedas, "segundos_por_foto": busquedas * ms_por_busqueda[c["variante"]] / 1000,
                      "acierto": 100 * (f["resultado"] == "acierto").mean(),
                      "error_centro": f.loc[f["resultado"] == "acierto", "error_centro"].median(),
                      "umbral": umbral, **b.loc[umbral, ["precision", "recall", "F0.5"]].to_dict()})
    return pd.DataFrame(filas)


def _agregar(archivo, filas, columnas):
    pd.DataFrame(filas, columns=columnas).round(6).to_csv(archivo, mode="a", header=not archivo.exists(), index=False)


def buscar_mismo_equipo(procesos=8):
    """Una plantilla por toma de CAm-24, y cada foto de CAm-24 buscada con las plantillas de su mismo lado, con la
    configuracion CONGELADA. Guarda la lista de plantillas y el mejor lugar de cada plantilla y escala en cada foto."""
    p = elegir_plantillas("cam24")
    p.round(6).to_csv(PLANTILLAS_CAM24, index=False)
    fotos = evaluacion.fotos_del_conjunto("cam24")
    MISMO_EQUIPO.unlink(missing_ok=True)
    for vista, g in p.groupby("vista"):
        recortes = cargar_plantillas(g, [CONGELADA["variante"]], JUEGOS_DE_ESCALAS[CONGELADA["escalas"]], [CONGELADA["margen"]])
        imagenes = fotos.loc[fotos["vista"] == vista, "imagen"].tolist()
        print(f"{vista}: {len(g)} plantillas, {len(recortes)} recortes, {len(imagenes)} fotos", flush=True)
        for filas, _ in buscar_en_fotos(imagenes, recortes, procesos):
            _agregar(MISMO_EQUIPO, filas, COLUMNAS)


def main():
    parser = argparse.ArgumentParser(description="Detector de yugo por busqueda de plantillas.")
    parser.add_argument("accion", choices=["elegir", "buscar", "predecir", "mismo-equipo"])
    parser.add_argument("--conjunto", choices=evaluacion.CONJUNTOS)
    parser.add_argument("--variante", choices=VARIANTES)
    parser.add_argument("--margen", type=float, choices=MARGENES)
    parser.add_argument("--margenes", type=float, nargs="+", choices=MARGENES, default=list(MARGENES),
                        help="para buscar: solo estos margenes, si los demas ya estan guardados")
    parser.add_argument("--escalas", type=int, choices=sorted(JUEGOS_DE_ESCALAS))
    parser.add_argument("--por-pozo", type=int, choices=POR_POZO)
    parser.add_argument("--procesos", type=int, default=8)
    parser.add_argument("--fotos", type=int, help="solo las primeras N fotos, para probar cuanto tarda")
    args = parser.parse_args()

    if args.accion == "elegir":
        p = elegir_plantillas()
        p.round(6).to_csv(PLANTILLAS, index=False)
        print(f"{len(p)} plantillas de {p['pozo'].nunique()} pozos en {PLANTILLAS}")
        return
    if args.accion == "mismo-equipo":
        buscar_mismo_equipo(args.procesos)
        return

    plantillas = pd.read_csv(PLANTILLAS)
    if args.accion == "buscar":
        # Se guarda foto por foto: si se corta, al volver a correr sigue con las que faltan
        AJUSTE.mkdir(parents=True, exist_ok=True)
        salida = AJUSTE / f"puntajes_{args.conjunto}.csv.gz"  # comprimido: sin comprimir pasa los 100 MB que acepta GitHub
        imagenes = muestra_de_ajuste()["imagen"] if args.conjunto == "val" else evaluacion.fotos_del_conjunto(args.conjunto)["imagen"]
        hechas = set()
        if salida.exists():
            guardadas = pd.read_csv(salida, usecols=["imagen", "margen"])
            hechas = set(guardadas.loc[guardadas["margen"].round(2).isin(args.margenes), "imagen"])
        faltan = [i for i in imagenes if i not in hechas][:args.fotos]
        recortes = cargar_plantillas(plantillas, margenes=args.margenes)
    else:
        c = {k: CONGELADA[k] if getattr(args, k) is None else getattr(args, k) for k in ["variante", "margen", "escalas", "por_pozo"]}
        faltan = evaluacion.fotos_del_conjunto(args.conjunto)["imagen"].tolist()[:args.fotos]
        usadas = plantillas[plantillas["orden"] <= c["por_pozo"]]
        recortes = cargar_plantillas(usadas, [c["variante"]], JUEGOS_DE_ESCALAS[c["escalas"]], [c["margen"]])
        evaluacion.PREDICCIONES.mkdir(parents=True, exist_ok=True)
        salida = evaluacion.PREDICCIONES / f"plantillas_{args.conjunto}.csv"
        salida.unlink(missing_ok=True)

    print(f"{len(recortes)} recortes, {len(faltan)} fotos", flush=True)
    inicio = time.perf_counter()
    for n, (filas, segundos) in enumerate(buscar_en_fotos(faltan, recortes, args.procesos), 1):
        if args.accion == "predecir":
            mejor = max(filas, key=lambda f: f["puntaje"])
            _agregar(salida, [{**mejor, "conf": mejor["puntaje"]}], ["imagen", "conf", "cx", "cy", "w", "h", "toma_plantilla", "escala"])
        else:
            _agregar(salida, filas, COLUMNAS)
        if n % 10 == 0 or n == len(faltan):
            print(f"{n}/{len(faltan)} fotos, {segundos:.1f} s la ultima, {time.perf_counter() - inicio:.0f} s en total", flush=True)


if __name__ == "__main__":
    main()
