"""posicion.py sobre un video sintético donde se sabe, a la centésima de píxel, dónde está el yugo y cuánto se movió la
cámara. La tabla que recibe imita los defectos medidos en el híbrido: cada semilla trae su propio corrimiento y todo
lleva sumado el movimiento de la cámara.
"""
import cv2
import numpy as np
import pandas as pd
import pytest

from src.pipeline import posicion as pf

FPS, ANCHO, ALTO, LADO, CUADROS, X = 30, 640, 480, 40, 300, 320.0
AZAR = np.random.default_rng(3)
FONDO = cv2.resize(AZAR.integers(40, 216, (80, 100), np.uint8), (ANCHO + 80, ALTO + 80), interpolation=cv2.INTER_CUBIC)
YUGO = cv2.resize(AZAR.integers(0, 256, (10, 10), np.uint8), (LADO, LADO), interpolation=cv2.INTER_CUBIC)

i = np.arange(CUADROS)
VERDAD = 240 + 130 * np.sin(2 * np.pi * i / (FPS * 5))      # el yugo, sin la cámara
CAMARA = 6 * np.sin(2 * np.pi * i / 170) + 0.02 * i         # sube, baja y deriva


def _correr(imagen, dx, dy, tamaño):
    return cv2.warpAffine(imagen, np.float32([[1, 0, dx], [0, 1, dy]]), tamaño, flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT)


def _video(ruta, fondo=FONDO, yugo=YUGO, verdad=VERDAD):
    escritor = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*"FFV1"), FPS, (ANCHO, ALTO))  # sin pérdida
    for y, c in zip(verdad, CAMARA):
        cuadro = _correr(fondo, -40, -40 + c, (ANCHO, ALTO))
        if yugo is not None:
            arriba = y + c - LADO / 2 + 0.5
            entero = int(np.floor(arriba))
            con_borde = cv2.copyMakeBorder(yugo, 1, 1, 0, 0, cv2.BORDER_REPLICATE)
            cuadro[entero:entero + LADO, 300:340] = _correr(con_borde, 0, arriba - entero, (LADO, LADO + 2))[1:LADO + 1]
        escritor.write(cv2.cvtColor(cuadro, cv2.COLOR_GRAY2BGR))
    escritor.release()
    return ruta


def _tabla(verdad=VERDAD):
    """Lo que daría el híbrido: ±2 px propios de cada semilla (una cada 5 cuadros), con la cámara sumada."""
    corrimiento = np.repeat(np.random.default_rng(5).uniform(-2, 2, CUADROS // 5), 5)
    return pd.DataFrame({
        "cuadro": i, "estado": np.where(i % 5 == 0, "yolo", "plantilla"), "x": X, "y": verdad + CAMARA + corrimiento,
        "w": float(LADO), "h": float(LADO), "yolo_conf": np.where(i % 5 == 0, 0.9, np.nan)})


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    return _video(tmp_path_factory.mktemp("fina") / "v.avi")


def _error(y, verdad=VERDAD):
    """Desvío contra la verdad; un corrimiento fijo no importa (se deriva)."""
    d = y - verdad
    return float(np.nanstd(d))


def test_saca_los_saltos_de_las_semillas_y_la_camara(video):
    tabla = _tabla()
    y, camara, datos = pf.medir(video, tabla)
    assert _error(tabla["y"].to_numpy()) > 3  # lo que entra
    assert _error(y) < 0.15                   # lo que sale
    assert camara == pytest.approx(CAMARA - CAMARA[0], abs=0.2) and camara[0] == pytest.approx(0, abs=0.01)
    assert datos["metodo"] == "recortes" and datos["camara"] == "pozo" and len(datos["referencias"]) >= 6
    assert datos["cobertura_pct"] == 100 and datos["desacuerdo_px"] < 0.3 and datos["puntos"] >= pf.MIN_PUNTOS
    assert datos["camara_px"] == pytest.approx(np.ptp(CAMARA), abs=0.3)


def test_no_se_inventa_donde_el_hibrido_no_vio_el_yugo(video):
    tabla = _tabla()
    tabla.loc[100:129, ["x", "y", "w", "h", "yolo_conf"]] = np.nan
    y, _, datos = pf.medir(video, tabla)
    assert np.isnan(y[100:130]).all() and np.isfinite(np.delete(y, np.s_[100:130])).all()
    assert _error(y) < 0.15 and datos["cobertura_pct"] == 100  # la cobertura es sobre lo que vio el híbrido


def test_si_los_recortes_no_se_reconocen_usa_la_posicion_del_hibrido_sin_la_camara(tmp_path):
    # en el video no hay yugo: los recortes son de fondo y en los demás cuadros no aparecen a la altura de la tabla
    tabla = _tabla()
    y, camara, datos = pf.medir(_video(tmp_path / "v.avi", yugo=None), tabla)
    assert datos["metodo"] == "detector" and datos["camara"] == "pozo"
    assert y == pytest.approx(tabla["y"].to_numpy() - camara)
    assert _error(y) < 0.5 * _error(tabla["y"].to_numpy())


def test_sin_puntos_quietos_usa_la_camara_de_respaldo_o_lo_dice(tmp_path):
    video = _video(tmp_path / "v.avi", fondo=np.full_like(FONDO, 128))
    y, camara, datos = pf.medir(video, _tabla(), camara_de_respaldo=CAMARA)
    assert datos["camara"] == "respaldo" and np.array_equal(camara, CAMARA) and _error(y) < 0.3
    with pytest.raises(pf.NoSePuede, match="puntos quietos"):
        pf.medir(video, _tabla())


@pytest.mark.parametrize("caso, motivo", [("detenido", "detenido"), ("nada", "no se detectó"), ("lento", "demasiado")])
def test_cuando_no_se_puede_dice_por_que(video, caso, motivo):
    tabla, opciones = _tabla(), {}
    if caso == "detenido":
        tabla["y"] = 240.0
    elif caso == "nada":
        tabla[["x", "y", "w", "h", "yolo_conf"]] = np.nan
    else:
        opciones = {"limite_s": 0}
    with pytest.raises(pf.NoSePuede, match=motivo):
        pf.medir(video, tabla, **opciones)


def test_los_recortes_salen_enteros_de_la_imagen():
    # semillas pegadas al borde de arriba: su recorte quedaría cortado y no se eligen
    tabla = _tabla(20 + 0 * VERDAD + np.linspace(-15, 400, CUADROS))
    yugo = pf._Yugo(tabla)
    elegidos = yugo.elegir(tabla["yolo_conf"].to_numpy(), ANCHO, ALTO)
    assert elegidos and all(tabla["y"][k] - yugo.h >= 0 and k % 5 == 0 for k in elegidos)


def test_combinar_saca_el_corrimiento_de_cada_recorte_y_pide_dos():
    base = np.linspace(100, 200, 60)
    alturas = base[:, None] + np.array([0.0, 1.5, -2.0, 0.7, 3.0])
    parecidos = np.full(alturas.shape, 0.8)
    alturas[10, :4] = np.nan   # queda uno solo: no hay con qué controlarlo y ese cuadro no se mide
    alturas[20, 1] += 15       # uno que en ese cuadro se fue a otro lado: no se usa
    y, desacuerdo = pf._combinar(alturas, parecidos)
    assert np.isnan(y[10]) and np.isfinite(np.delete(y, 10)).all()
    assert np.nanstd(y - base) < 1e-9 and np.nanmax(desacuerdo) < 1e-6


def test_el_relevo_entre_recortes_no_mete_saltos():
    # cada recorte se reconoce solo cerca de su altura, y su lectura se tuerce un poco al alejarse (la perspectiva)
    y0 = 500 + 400 * np.sin(np.linspace(0, 6 * np.pi, 1500))
    donde = np.linspace(100, 900, 7)
    lejos = (y0[:, None] - donde) / 800
    parecidos = 0.97 - 1.4 * np.abs(lejos)
    alturas = y0[:, None] + 2 * lejos + np.array([1.0, -2, 0.5, 0, 2, -1, 1.5])
    alturas[parecidos < pf.PARECIDO_MINIMO] = np.nan
    y, _ = pf._combinar(alturas, np.where(np.isfinite(alturas), parecidos, np.nan))
    d = y - y0
    assert np.isfinite(y).all() and np.abs(np.diff(d)).max() < 0.05


def test_un_recorte_que_no_se_puede_enlazar_no_se_usa():
    base = np.linspace(0, 100, 90)
    alturas = np.full((90, 4), np.nan)
    alturas[:60, :3] = base[:60, None] + np.array([0.0, 1.0, 2.0])
    alturas[60:, 3] = base[60:] + 50  # nunca coincide en un cuadro con los otros: no se sabe su corrimiento
    corrimiento = pf._corrimientos(alturas)
    assert np.isnan(corrimiento[3]) and np.diff(corrimiento[:3]) == pytest.approx([1.0, 1.0])
    y, _ = pf._combinar(alturas, np.full(alturas.shape, 0.9))
    assert np.isfinite(y[:60]).all() and np.isnan(y[60:]).all()
    assert np.isnan(pf._corrimientos(alturas[:, :1])).all()
