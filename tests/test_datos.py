"""Los datos y el split del MVP, comprobados solo con los CSV del repo (no hacen falta las fotos)."""
import pandas as pd
import pytest

from src.notebooks import config, datos, split


@pytest.fixture(scope="module")
def manifiesto():
    return datos.corregir_manifiesto(datos.cargar_manifiesto())


@pytest.fixture(scope="module")
def alcance(manifiesto):
    """Las fotos con las que se trabajó: laterales, sin CAm-24 y sin las que resultaron no ser laterales."""
    a, _ = datos.filtrar_alcance(manifiesto)
    return datos.limpiar_alcance(manifiesto, a)


@pytest.fixture(scope="module")
def cajas():
    return datos.cargar_cajas()


@pytest.fixture(scope="module")
def asignacion():
    return pd.read_csv(config.PROCESADOS / "split.csv").set_index("pozo")


def test_el_manifiesto_tiene_las_filas_y_columnas_esperadas():
    d = pd.read_csv(config.MANIFIESTO)
    assert d.shape == (config.MANIFIESTO_FILAS, config.MANIFIESTO_COLUMNAS)
    assert d["imagen"].is_unique


def test_las_rutas_apuntan_a_la_carpeta_de_datos_de_esta_maquina():
    d = datos.cargar_manifiesto()
    assert d["ruta"].str.startswith(f"{config.DATOS}/").all()


def test_el_alcance_son_laterales_de_43_pozos_sin_cam24(alcance):
    a, registro = alcance
    assert (len(a), a["pozo"].nunique(), a["toma_id"].nunique()) == (4352, 43, 96)
    assert set(a["vista"]) == datos.VISTAS_LATERALES and datos.POZO_ILUMINACION not in set(a["pozo"])
    assert not a["no_lateral"].any() and not a["lado_invertido"].any()
    assert registro["fotos"].tolist() == [4430, 4352]  # se sacan 78 fotos diagonales
    assert registro["lados_corregidos"].iloc[-1] == 290


def test_las_cajas_estan_dentro_de_la_foto(cajas):
    redondeo = 1e-6  # el CSV guarda 6 decimales
    for centro, lado in (("cx", "w"), ("cy", "h")):
        assert (cajas[lado] > 0).all()
        assert (cajas[centro] - cajas[lado] / 2 >= -redondeo).all()
        assert (cajas[centro] + cajas[lado] / 2 <= 1 + redondeo).all()


def test_cada_caja_es_de_una_foto_del_manifiesto_y_no_hay_repetidas(cajas):
    assert cajas["imagen"].isin(pd.read_csv(config.MANIFIESTO, usecols=["imagen"])["imagen"]).all()
    assert not cajas.duplicated(["imagen", "caja"]).any()


def test_todas_las_fotos_del_alcance_tienen_caja(alcance, cajas):
    a, _ = alcance
    assert a["imagen"].isin(cajas["imagen"]).all()


def test_el_split_reparte_26_8_y_9_pozos(alcance, asignacion):
    a, _ = alcance
    assert asignacion.index.is_unique and set(asignacion.index) == set(a["pozo"])
    assert asignacion["conjunto"].value_counts().to_dict() == {"train": 26, "val": 8, "test": 9}
    assert all(asignacion.loc[pozo, "conjunto"] == conjunto for pozo, conjunto in split.FIJOS.items())


def test_ningun_pozo_video_ni_toma_esta_en_dos_conjuntos(alcance, asignacion):
    a, _ = alcance
    assert split.fuga(a, asignacion["conjunto"].to_dict()).to_dict() == {"pozo": 0, "video_id": 0, "toma_id": 0}


def test_las_fotos_por_pozo_del_split_coinciden_con_los_datos(alcance, asignacion):
    a, _ = alcance
    assert (asignacion["fotos"] == a.groupby("pozo").size().reindex(asignacion.index)).all()


def test_con_la_semilla_42_se_vuelve_a_obtener_el_mismo_split(alcance, asignacion):
    a, _ = alcance
    nuevo, _ = split.generar(a, datos.perfil_pozos(a))
    assert nuevo.to_dict() == asignacion["conjunto"].to_dict()
