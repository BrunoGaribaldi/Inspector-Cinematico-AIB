from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

UMBRAL_CASI_DUPLICADO = 4  # bits de diferencia entre huellas de 64 bits


def _bits_distintos(x):
    """Cuenta los bits en 1 de cada entero de 64 bits (popcount vectorizado)."""
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8)


def distancias(a):
    """Matriz de distancias de Hamming entre las huellas perceptuales de todas las fotos."""
    h = np.array([int(x, 16) for x in a["phash"]], dtype=np.uint64)
    return _bits_distintos(h[:, None] ^ h[None, :])


def pares_por_nivel(a, D):
    """Distancias de todos los pares de fotos, con el nivel que comparten (toma, video, pozo o ninguno)."""
    i, j = np.triu_indices(len(a), 1)
    misma = lambda col: a[col].to_numpy()[i] == a[col].to_numpy()[j]
    nivel = np.select([misma("toma_id"), misma("video_id"), misma("pozo")],
                      ["misma toma", "mismo video, otra toma", "mismo pozo, otro video"], "pozos distintos")
    return pd.DataFrame({"i": i, "j": j, "distancia": D[i, j], "nivel": nivel})


def fotos_distintas(a, umbral=UMBRAL_CASI_DUPLICADO):
    """Recorre cada toma a lo largo de la carrera y cuenta las fotos que se diferencian de todas las anteriores."""
    conteo = {}
    for toma, g in a.sort_values("fase").groupby("toma_id"):
        h = np.array([int(x, 16) for x in g["phash"]], dtype=np.uint64)
        elegidas = []
        for x in h:
            if not elegidas or _bits_distintos(np.array(elegidas) ^ x).min() > umbral:
                elegidas.append(x)
        conteo[toma] = len(elegidas)
    return pd.Series(conteo, name="fotos_distintas")


# Umbrales fijos, elegidos mirando las fotos (paso 3 de 02_eda). No se usan para sacar fotos:
# marcan condiciones dificiles para despues medir el rendimiento en cada una.
ESCALA_COMUN = (960, 540)
NITIDEZ_BAJA = 500    # varianza del Laplaciano a ESCALA_COMUN: debajo, el yugo se ve blando o con bruma
ZONAS_OSCURAS = 5     # % de pixeles casi negros (< 5 de 255)
DESTELLO = 2          # % de pixeles casi blancos (> 250 de 255)


def _nitidez(ruta):
    gris = cv2.imread(ruta, cv2.IMREAD_GRAYSCALE)
    gris = cv2.resize(gris, ESCALA_COMUN, interpolation=cv2.INTER_AREA)
    return cv2.Laplacian(gris, cv2.CV_64F).var()


def nitidez_comun(a, hilos=16):
    """Nitidez con todas las fotos llevadas al mismo tamano.

    La columna `nitidez` del manifiesto se calculo sobre la foto achicada 4 veces, asi que
    una 4K se midio a 960x540 y una 1080p a 480x270: no son comparables entre si.
    """
    with ThreadPoolExecutor(hilos) as ex:
        return pd.Series(list(ex.map(_nitidez, a["ruta"])), index=a.index, name="nitidez_comun")


def marcar_calidad(a):
    a = a.copy()
    if "nitidez_comun" not in a:
        a["nitidez_comun"] = nitidez_comun(a)
    a["nitidez_baja"] = a["nitidez_comun"] < NITIDEZ_BAJA
    a["zonas_oscuras"] = a["pct_negro"] > ZONAS_OSCURAS
    a["destello"] = a["pct_quemado"] > DESTELLO
    return a


def _yugo_y_fondo(f):
    gris = cv2.imread(f.ruta, cv2.IMREAD_GRAYSCALE)
    H, W = gris.shape
    x1, x2, y1, y2 = int((f.cx - f.w / 2) * W), int((f.cx + f.w / 2) * W), int((f.cy - f.h / 2) * H), int((f.cy + f.h / 2) * H)
    w, h = x2 - x1, y2 - y1
    X1, Y1 = max(0, x1 - w), max(0, y1 - h)
    region = gris[Y1:y2 + h, X1:x2 + w]
    aro = np.ones(region.shape, bool)
    aro[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
    centro = gris[y1 + int(0.2 * h):y2 - int(0.2 * h), x1 + int(0.2 * w):x2 - int(0.2 * w)]
    return np.median(gris[y1:y2, x1:x2]), np.median(region[aro]), centro.std()


def medir_yugo(fotos, por_toma=8, hilos=8):
    """Brillo del yugo contra su fondo y textura adentro de la caja, una fila por toma.

    fotos necesita las columnas de la caja (cx, cy, w, h). Una silueta da un yugo mucho mas oscuro
    que el fondo o una caja casi sin textura. La pintura oscura tambien baja el brillo, asi que
    estas medidas ayudan a marcar el contraluz pero no lo deciden solas.
    """
    muestra = pd.concat([g.sort_values("fase").iloc[np.unique(np.linspace(0, len(g) - 1, por_toma).astype(int))]
                         for _, g in fotos.groupby("toma_id")])
    with ThreadPoolExecutor(hilos) as ex:
        medidas = np.array(list(ex.map(_yugo_y_fondo, muestra.itertuples())))
    muestra = muestra.assign(yugo=medidas[:, 0], fondo=medidas[:, 1], textura=medidas[:, 2])
    muestra["yugo_sobre_fondo"] = muestra["yugo"] / muestra["fondo"].clip(lower=1)
    return muestra.groupby("toma_id")[["yugo", "fondo", "yugo_sobre_fondo", "textura"]].median()
