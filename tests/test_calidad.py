from src import calidad, datos


def _alcance():
    d = datos.corregir_manifiesto(datos.cargar_manifiesto())
    a, _ = datos.filtrar_alcance(d)
    a, _ = datos.limpiar_alcance(d, a)
    return a.reset_index(drop=True)


def test_no_hay_la_misma_escena_en_dos_pozos():
    # si la hubiera, cortar por pozo no evitaria la fuga
    a = _alcance()
    pares = calidad.pares_por_nivel(a, calidad.distancias(a))
    entre_pozos = pares[pares["nivel"] == "pozos distintos"]
    assert (entre_pozos["distancia"] <= calidad.UMBRAL_CASI_DUPLICADO).sum() == 0
