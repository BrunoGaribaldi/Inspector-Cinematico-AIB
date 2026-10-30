import json

import pandas as pd
import pytest

from src import anotacion, datos, split


@pytest.fixture(scope="module")
def lista():
    d = datos.corregir_manifiesto(datos.cargar_manifiesto())
    a, _ = datos.filtrar_alcance(d)
    a, _ = datos.limpiar_alcance(d, a)
    asignacion, _ = split.generar(a, datos.perfil_pozos(a), candidatos=30)
    return anotacion.armar_lista(a, asignacion)


def test_todas_las_fotos_una_vez(lista):
    assert len(lista) == 3932 and lista["imagen"].is_unique
    assert lista.groupby("conjunto")["orden"].apply(lambda s: s.is_unique).all()


def test_preanotadas_son_las_que_tienen_caja_del_modelo_viejo(lista):
    assert (lista["preanotada"] == lista["yolo_conf"].notna()).all()
    assert lista.groupby("conjunto")["preanotada"].any().all()


def test_cortar_la_lista_deja_pozos_parejos(lista):
    val = lista[lista["conjunto"] == "val"].sort_values("orden")
    tam = val.head(200).groupby("pozo").size()
    assert tam.max() - tam.min() <= 1


def test_cajas_dentro_de_la_foto(lista):
    tareas = [anotacion.tarea(r) for _, r in lista[lista["preanotada"]].iterrows()]
    v = pd.DataFrame([t["predictions"][0]["result"][0]["value"] for t in tareas])
    assert (v["x"] >= 0).all() and (v["y"] >= 0).all()
    assert ((v["x"] + v["width"]) <= 100.01).all() and ((v["y"] + v["height"]) <= 100.01).all()


def test_un_archivo_por_conjunto(lista, tmp_path):
    archivos = anotacion.exportar(lista, tmp_path)
    assert set(archivos) == set(anotacion.CONJUNTOS)
    tareas = {c: json.loads((tmp_path / archivos[c][0]).read_text(encoding="utf-8")) for c in archivos}
    assert sum(len(t) for t in tareas.values()) == len(lista)
    for c, g in lista.groupby("conjunto"):
        assert sum("predictions" in t for t in tareas[c]) == g["preanotada"].sum()
