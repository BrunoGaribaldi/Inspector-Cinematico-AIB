import pytest

from src import predecir


def test_las_cajas_salen_ordenadas_por_confianza_en_pixeles_y_en_fraccion():
    r = predecir.cajas_a_dict("foto.jpg", 2000, 1000, [[100, 100, 300, 200], [900, 400, 1100, 600]], [0.8, 0.95])
    assert [c["confianza"] for c in r["cajas"]] == [0.95, 0.8]
    primera = r["cajas"][0]
    assert (primera["x1"], primera["y2"]) == (900, 600)
    assert (primera["cx"], primera["cy"], primera["w"], primera["h"]) == (0.5, 0.5, 0.1, 0.2)


def test_sin_cajas_la_foto_queda_con_una_lista_vacia():
    assert predecir.cajas_a_dict("foto.jpg", 3840, 2160, [], [])["cajas"] == []


def test_una_foto_que_no_existe_corta_antes_de_cargar_el_modelo(tmp_path):
    with pytest.raises(SystemExit):
        predecir.leer_argumentos([str(tmp_path / "no_existe.jpg")])


def test_el_umbral_tiene_que_estar_entre_0_y_1(tmp_path):
    foto = tmp_path / "foto.jpg"
    foto.write_bytes(b"")
    with pytest.raises(SystemExit):
        predecir.leer_argumentos([str(foto), "--umbral", "75"])
