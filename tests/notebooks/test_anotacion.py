import pandas as pd
import pytest

from src.notebooks import anotacion, datos


@pytest.fixture(scope="module")
def alcance():
    d = datos.corregir_manifiesto(datos.cargar_manifiesto())
    a, _ = datos.filtrar_alcance(d)
    a, _ = datos.limpiar_alcance(d, a)
    return a


def test_semillas_repartidas_con_la_primera_y_la_ultima(alcance):
    for _, g in alcance.groupby("toma_id"):
        s = anotacion.elegir_semillas(g)
        assert s["fase"].min() == g["fase"].min() and s["fase"].max() == g["fase"].max()
        assert len(s) >= min(len(g), anotacion.SEMILLAS_MINIMAS)


def test_cantidad_de_semillas():
    g = pd.DataFrame({"fase": [i / 79 for i in range(80)]})
    assert len(anotacion.elegir_semillas(g.head(40))) == 10
    assert len(anotacion.elegir_semillas(g)) == round(80 / anotacion.FOTOS_POR_SEMILLA)


def test_cajas_sugeridas_dentro_de_la_foto(alcance):
    tareas = [anotacion.tarea(r) for _, r in alcance[alcance["yolo_conf"].notna()].iterrows()]
    v = pd.DataFrame([t["predictions"][0]["result"][0]["value"] for t in tareas])
    assert (v["x"] >= 0).all() and (v["y"] >= 0).all()
    assert ((v["x"] + v["width"]) <= 100.01).all() and ((v["y"] + v["height"]) <= 100.01).all()


def test_sin_caja_del_modelo_viejo_no_hay_sugerencia(alcance):
    r = alcance[alcance["yolo_conf"].isna()].iloc[0]
    assert "predictions" not in anotacion.tarea(r)


def test_vuelos_de_cam24_existen():
    d = datos.cargar_manifiesto()
    tomas = d[d["pozo"] == datos.POZO_ILUMINACION]["toma_id"]
    for par in anotacion.VUELOS_CAM24.values():
        for inicio in par:
            assert tomas.str.contains(inicio).any()
