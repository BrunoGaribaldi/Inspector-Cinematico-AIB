import numpy as np
import pandas as pd
import pytest

from src.notebooks import plantillas

ALTO, ANCHO = 1080, plantillas.ANCHO_TRABAJO


def _foto_con_yugo(x, y, lado=40, semilla=0):
    """Una foto gris pareja con un cuadrado de ruido (el "yugo") en (x, y). Devuelve la foto en BGR y el yugo."""
    yugo = np.random.default_rng(semilla).integers(0, 256, (lado, lado), dtype=np.uint8)
    gris = np.full((ALTO, ANCHO), 128, np.uint8)
    gris[y:y + lado, x:x + lado] = yugo
    return np.repeat(gris[:, :, None], 3, axis=2), yugo


def _recorte(arr, variante="gris"):
    return {"toma_plantilla": "t", "escala": 1.0, "variante": variante, "margen": 0.0, "arr": arr,
            "caja": (0, 0, arr.shape[1], arr.shape[0]), "desvio": float(arr.std())}


def test_cada_variante_devuelve_una_imagen_del_mismo_tamano():
    foto = np.random.default_rng(0).integers(0, 256, (ALTO, ANCHO, 3), dtype=np.uint8)
    assert plantillas.transformar(foto, "color").shape == (ALTO, ANCHO, 3)
    for variante in ["gris", "clahe", "sobel"]:
        assert plantillas.transformar(foto, variante).shape == (ALTO, ANCHO)
    assert plantillas.transformar(foto, "sobel").dtype == np.float32
    with pytest.raises(ValueError):
        plantillas.transformar(foto, "canny")


def test_encuentra_el_yugo_y_devuelve_su_caja_como_fraccion_de_la_foto():
    foto, yugo = _foto_con_yugo(x=600, y=300)
    [f] = plantillas.buscar_en_foto(foto, [_recorte(yugo)])
    assert f["puntaje"] == pytest.approx(1, abs=1e-4)
    assert (f["cx"], f["cy"]) == pytest.approx(((600 + 20) / ANCHO, (300 + 20) / ALTO))
    assert (f["w"], f["h"]) == pytest.approx((40 / ANCHO, 40 / ALTO))


def test_una_copia_casi_lisa_del_yugo_no_cuenta():
    # Con casi nada de contraste, la correlacion normalizada igual da alta: la ventana se descarta y vale 0
    _, yugo = _foto_con_yugo(x=0, y=0)
    gris = np.full((ALTO, ANCHO), 128, np.uint8)
    gris[300:340, 600:640] = 128 + np.round((yugo.astype(float) - yugo.mean()) * 0.03).astype(np.int16)
    foto = np.repeat(gris[:, :, None], 3, axis=2)
    [f] = plantillas.buscar_en_foto(foto, [_recorte(yugo)])
    assert f["puntaje"] == 0


def test_cada_toma_nueva_de_un_pozo_es_la_que_mas_se_diferencia():
    tomas = pd.DataFrame({"toma_id": ["P_1", "P_2", "P_3"], "franja": ["manana", "manana", "tarde"],
                          "vista": ["laterali", "laterald", "laterali"]})
    orden = plantillas.ordenar_tomas(tomas)
    assert tomas.assign(orden=orden).set_index("toma_id")["orden"].to_dict() == {"P_1": 1, "P_3": 2, "P_2": 3}


def test_una_configuracion_usa_solo_sus_plantillas_y_escalas():
    elegidas = pd.DataFrame({"toma_id": ["a", "b"], "orden": [1, 2]})
    puntajes = pd.DataFrame({
        "imagen": ["f"] * 4, "variante": ["gris"] * 4, "margen": [0.0] * 4,
        "toma_plantilla": ["a", "b", "a", "a"], "escala": [1.0, 1.0, 0.72, 0.85], "puntaje": [0.5, 0.9, 0.8, 0.6],
        "cx": [0.1, 0.2, 0.3, 0.4], "cy": [0.5] * 4, "w": [0.02] * 4, "h": [0.04] * 4})
    m = plantillas.mejor_por_foto(puntajes, elegidas, "gris", 0.0, escalas=3, por_pozo=1)
    assert m["cx"].tolist() == [0.4] and m["conf"].tolist() == [0.6]
    assert plantillas.mejor_por_foto(puntajes, elegidas, "gris", 0.0, escalas=5, por_pozo=2)["cx"].tolist() == [0.2]


def test_el_ajuste_compara_144_configuraciones_distintas():
    c = pd.DataFrame(plantillas.configuraciones())
    assert len(c) == 4 * 4 * 3 * 3 and not c.duplicated().any()


def test_el_barrido_cuenta_una_caja_por_foto_con_cada_umbral():
    yugo = (0.5, 0.5, 0.02, 0.04)
    reales = pd.DataFrame([("a", *yugo), ("b", *yugo)], columns=["imagen", "cx", "cy", "w", "h"])
    predichas = pd.DataFrame([("a", 0.8, *yugo), ("b", 0.6, 0.1, 0.1, 0.02, 0.04)], columns=["imagen", "conf", "cx", "cy", "w", "h"])
    b = plantillas.barrido(reales, predichas)
    assert (b.loc[0.7, "precision"], b.loc[0.7, "recall"]) == (1, 0.5)
    assert (b.loc[0.5, "precision"], b.loc[0.5, "recall"]) == (0.5, 0.5)


def test_las_plantillas_salen_de_cajas_hechas_a_mano_en_train():
    c = plantillas.candidatas()
    split = pd.read_csv(plantillas.config.PROCESADOS / "split.csv", index_col="pozo")["conjunto"]
    assert (c["pozo"].map(split) == "train").all() and (c["origen"] == "humana").all()
    assert not c["imagen"].duplicated().any()
    assert c["toma_id"].nunique() == 52 and c["pozo"].nunique() == 26
    muestra = plantillas.muestra_de_ajuste()
    assert len(muestra) == 190 and (muestra["pozo"].map(split) == "val").all()
