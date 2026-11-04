import cv2
import numpy as np
import pandas as pd
import pytest

from src.notebooks import propagacion

ANCHO, ALTO = 1920, 1080
LADO = 80


def _escena(tmp_path, n=12, salto=None):
    """Una pieza con textura que baja a lo largo de la toma sobre un fondo fijo. salto mueve la camara en una foto."""
    rng = np.random.default_rng(0)
    fondo = cv2.GaussianBlur(rng.integers(90, 170, (ALTO, ANCHO), dtype=np.uint8), (0, 0), 3)
    pieza = rng.integers(0, 90, (LADO, LADO), dtype=np.uint8)
    filas, reales = [], {}
    for i in range(n):
        im = fondo.copy()
        x, y = 900, 150 + 60 * i
        im[y:y + LADO, x:x + LADO] = pieza
        if salto is not None and i == salto[0]:
            im = np.roll(im, salto[1], axis=1)
            x += salto[1]
        ruta = tmp_path / f"{i}.png"
        cv2.imwrite(str(ruta), im)
        reales[i] = {"x": 100 * x / ANCHO, "y": 100 * y / ALTO, "width": 100 * LADO / ANCHO, "height": 100 * LADO / ALTO}
        filas.append({"fase": i / (n - 1), "ruta": ruta, "ancho": ANCHO, "alto": ALTO})
    return pd.DataFrame(filas), reales


def _con_semillas(toma, reales, indices):
    toma = toma.copy()
    toma["caja"] = pd.Series([reales[i] if i in indices else None for i in toma.index], index=toma.index, dtype=object)
    return toma


def _iou(a, b):
    return propagacion.iou(propagacion.a_pixeles(a, ANCHO, ALTO), propagacion.a_pixeles(b, ANCHO, ALTO))


def test_a_pixeles_y_a_porcentaje_son_inversas():
    caja = {"x": 10.0, "y": 20.0, "width": 2.0, "height": 4.0}
    vuelta = propagacion.a_porcentaje(propagacion.a_pixeles(caja, ANCHO, ALTO), ANCHO, ALTO)
    assert vuelta == pytest.approx(caja)


def test_iou_de_cajas_conocidas():
    a = np.array([0, 0, 10, 10])
    assert propagacion.iou(a, a) == pytest.approx(1)
    assert propagacion.iou(a, np.array([20, 20, 30, 30])) == 0
    assert propagacion.iou(a, np.array([0, 0, 10, 5])) == pytest.approx(0.5)


def test_encuentra_la_pieza_en_las_fotos_sin_semilla(tmp_path):
    toma, reales = _escena(tmp_path)
    toma = _con_semillas(toma, reales, {0, 4, 8, 11})
    salida = propagacion.propagar_toma(toma, propagacion.leer_fotos(toma))
    assert set(salida) == set(toma.index) - {0, 4, 8, 11}
    assert all(_iou(x["caja"], reales[i]) > 0.9 for i, x in salida.items())


def test_interpola_el_tamano_entre_semillas(tmp_path):
    toma, reales = _escena(tmp_path)
    grande = dict(reales[11], width=2 * reales[11]["width"])
    toma = _con_semillas(toma, {**reales, 11: grande}, {0, 11})
    salida = propagacion.propagar_toma(toma, propagacion.leer_fotos(toma))
    assert salida[1]["caja"]["width"] < salida[10]["caja"]["width"]


def test_busqueda_ancha_cuando_la_camara_salta(tmp_path):
    toma, reales = _escena(tmp_path, salto=(5, 500))
    toma = _con_semillas(toma, reales, {0, 4, 8, 11})
    salida = propagacion.propagar_toma(toma, propagacion.leer_fotos(toma))
    assert salida[5]["metodo"] == "ancha" and _iou(salida[5]["caja"], reales[5]) > 0.9


def test_ocultar_semillas_da_una_medida_por_semilla(tmp_path):
    toma, reales = _escena(tmp_path)
    toma = _con_semillas(toma, reales, {0, 4, 8, 11})
    control = propagacion.ocultar_semillas(toma, propagacion.leer_fotos(toma))
    assert set(control) == {0, 4, 8, 11}
    assert all(0 <= iou <= 1 for iou, _, _ in control.values())
    assert control[4][0] > 0.9


def test_simular_semillas_mide_las_fotos_sin_semilla(tmp_path):
    toma, reales = _escena(tmp_path)
    toma = _con_semillas(toma, reales, set(toma.index))
    iou = propagacion.simular_semillas(toma, propagacion.leer_fotos(toma), 4)
    assert len(iou) == len(toma) - 4
    assert min(iou.values()) > 0.9
