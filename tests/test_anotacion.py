import pandas as pd
import pytest

from src import anotacion, calidad, datos, split


@pytest.fixture(scope="module")
def lista():
    d = datos.corregir_manifiesto(datos.cargar_manifiesto())
    a, _ = datos.filtrar_alcance(d)
    a, _ = datos.limpiar_alcance(d, a)
    a = calidad.marcar_calidad(a)
    asignacion, _ = split.generar(a, datos.perfil_pozos(a), candidatos=30)
    return anotacion.armar_lista(a, asignacion)


def test_todas_las_fotos_una_vez_y_repartidas_por_mitades(lista):
    assert len(lista) == 3932 and lista["orden"].is_unique
    conteo = lista["anotador"].value_counts()
    assert conteo["los dos"] == anotacion.FOTOS_ACUERDO
    assert abs(conteo["bautista"] - conteo["bruno"]) <= 1


def test_acuerdo_primero_y_despues_val_test_train(lista):
    orden = lista.sort_values("orden")
    assert orden["acuerdo"].iloc[:anotacion.FOTOS_ACUERDO].all()
    resto = orden.loc[~orden["acuerdo"], "conjunto"]
    assert list(dict.fromkeys(resto)) == anotacion.ORDEN_CONJUNTOS


def test_test_y_acuerdo_sin_preanotacion(lista):
    assert not lista.loc[lista["conjunto"] == "test", "preanotada"].any()
    assert not lista.loc[lista["acuerdo"], "preanotada"].any()


def test_cortar_la_lista_deja_pozos_parejos(lista):
    # contando tambien las de acuerdo, que salen de las primeras de cada pozo
    val = lista[lista["conjunto"] == "val"].sort_values(["acuerdo", "orden"], ascending=[False, True])
    tam = val.head(200).groupby("pozo").size()
    assert tam.max() - tam.min() <= 1


def test_cajas_dentro_de_la_foto(lista):
    tareas = [anotacion.tarea(r) for _, r in lista[lista["preanotada"]].iterrows()]
    v = pd.DataFrame([t["predictions"][0]["result"][0]["value"] for t in tareas])
    assert (v["x"] >= 0).all() and (v["y"] >= 0).all()
    assert ((v["x"] + v["width"]) <= 100.01).all() and ((v["y"] + v["height"]) <= 100.01).all()
