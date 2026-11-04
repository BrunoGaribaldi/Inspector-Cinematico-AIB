import pytest

from src.notebooks import datos


@pytest.fixture(scope="module")
def cajas():
    return datos.cargar_cajas()


def test_todas_las_fotos_del_alcance_tienen_caja(cajas):
    d = datos.corregir_manifiesto(datos.cargar_manifiesto())
    a, _ = datos.filtrar_alcance(d)
    a, _ = datos.limpiar_alcance(d, a)
    assert set(a["imagen"]) <= set(cajas["imagen"])


def test_todas_las_cajas_son_de_fotos_del_manifiesto(cajas):
    assert set(cajas["imagen"]) <= set(datos.cargar_manifiesto()["imagen"])


def test_cajas_dentro_de_la_foto(cajas):
    assert (cajas["w"] > 0).all() and (cajas["h"] > 0).all()
    assert (cajas["cx"] - cajas["w"] / 2 >= -1e-5).all() and (cajas["cx"] + cajas["w"] / 2 <= 1 + 1e-5).all()
    assert (cajas["cy"] - cajas["h"] / 2 >= -1e-5).all() and (cajas["cy"] + cajas["h"] / 2 <= 1 + 1e-5).all()


def test_cada_caja_tiene_un_origen_conocido(cajas):
    assert set(cajas["origen"]) <= datos.ORIGENES_CAJA


def test_numeracion_de_cajas_por_foto(cajas):
    assert not cajas.duplicated(["imagen", "caja"]).any()
    assert (cajas.groupby("imagen")["caja"].min() == 1).all()
