import pytest

from src import datos, split


@pytest.fixture(scope="module")
def alcance():
    d = datos.corregir_manifiesto(datos.cargar_manifiesto())
    a, _ = datos.filtrar_alcance(d)
    a, _ = datos.limpiar_alcance(d, a)
    return a, datos.perfil_pozos(a)


def test_cuotas_suman_26_8_9_y_respetan_cada_estrato(alcance):
    a, pozos = alcance
    cuota = split.cuotas(pozos)
    assert cuota.sum().to_dict() == {"train": 26, "val": 8, "test": 9}
    assert (cuota.sum(axis=1) == pozos.groupby(split.ESTRATOS).size()).all()


def test_los_estratos_de_tres_o_mas_pozos_llegan_a_los_tres_conjuntos(alcance):
    _, pozos = alcance
    cuota = split.cuotas(pozos)
    grandes = pozos.groupby(split.ESTRATOS).size() >= 3
    assert grandes.sum() == 4
    assert (cuota[grandes] > 0).all(axis=None)


def test_split_es_reproducible_sin_fuga_y_respeta_los_fijos(alcance):
    a, pozos = alcance
    primero, puntajes = split.generar(a, pozos, candidatos=30)
    segundo, _ = split.generar(a, pozos, candidatos=30)
    assert primero.equals(segundo)
    assert split.desbalance(a, primero).sum() == puntajes.min()
    assert split.fuga(a, primero).sum() == 0
    assert all(primero[p] == c for p, c in split.FIJOS.items())
    assert set(primero.index) == set(a["pozo"])
    assert datos.POZO_ILUMINACION not in primero.index
