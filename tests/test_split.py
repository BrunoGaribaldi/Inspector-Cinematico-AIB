import pytest

from src import datos, split


@pytest.fixture(scope="module")
def alcance():
    d = datos.corregir_manifiesto(datos.cargar_manifiesto())
    a, _ = datos.filtrar_alcance(d)
    a, _ = datos.limpiar_alcance(d, a)
    return a, datos.perfil_pozos(a)


def test_cuotas_suman_24_8_8_y_respetan_cada_estrato(alcance):
    a, pozos = alcance
    cuota = split.cuotas(pozos)
    assert cuota.sum().to_dict() == {"train": 24, "val": 8, "test": 8}
    assert (cuota.sum(axis=1) == pozos.groupby(split.ESTRATOS).size()).all()


def test_split_es_reproducible_sin_fuga_y_con_e02_en_test(alcance):
    a, pozos = alcance
    primero, _ = split.generar(a, pozos, candidatos=30)
    segundo, _ = split.generar(a, pozos, candidatos=30)
    assert primero.equals(segundo)
    assert split.fuga(a, primero).sum() == 0
    assert primero["E02"] == "test"
    assert set(primero.index) == set(a["pozo"])
    assert datos.POZO_ILUMINACION not in primero.index
