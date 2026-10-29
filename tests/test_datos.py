from src import datos


def test_alcance_son_las_laterales_sin_el_pozo_de_iluminacion():
    a, _ = datos.filtrar_alcance(datos.cargar_manifiesto())
    assert len(a) == 4010
    assert a["pozo"].nunique() == 40
    assert set(a["vista"]) == datos.VISTAS_LATERALES
    assert datos.POZO_ILUMINACION not in set(a["pozo"])


def test_el_alcance_cumple_el_contrato():
    a, _ = datos.filtrar_alcance(datos.cargar_manifiesto())
    assert datos.validar(a).empty
