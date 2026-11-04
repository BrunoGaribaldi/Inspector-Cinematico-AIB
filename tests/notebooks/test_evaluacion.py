import numpy as np
import pandas as pd
import pytest

from src.notebooks import evaluacion

YUGO = (0.5, 0.5, 0.02, 0.04)


def _cajas(filas, conf=False):
    columnas = ["imagen", "conf", "cx", "cy", "w", "h"] if conf else ["imagen", "cx", "cy", "w", "h"]
    return pd.DataFrame(filas, columns=columnas)


def test_iou_de_cajas_iguales_separadas_y_corridas():
    assert evaluacion.iou(YUGO, [YUGO])[0] == pytest.approx(1)
    assert evaluacion.iou(YUGO, [(0.9, 0.9, 0.02, 0.04)])[0] == 0
    # corrida medio ancho: se superpone la mitad, IoU = 0,5 / 1,5
    assert evaluacion.iou(YUGO, [(0.51, 0.5, 0.02, 0.04)])[0] == pytest.approx(1 / 3)


def test_una_segunda_caja_sobre_el_mismo_yugo_es_falso_positivo():
    reales = _cajas([("a", *YUGO)])
    predichas = _cajas([("a", 0.9, *YUGO), ("a", 0.6, 0.501, 0.5, 0.02, 0.04), ("a", 0.3, 0.1, 0.1, 0.02, 0.04)], conf=True)
    e = evaluacion.emparejar(reales, predichas)
    assert e["tp"].tolist() == [True, False, False]
    m = evaluacion.metricas(e, total_reales=1, umbral=0.5)
    assert (m["TP"], m["FP"], m["FN"]) == (1, 1, 0)
    assert m["precision"] == pytest.approx(0.5) and m["recall"] == 1


def test_una_caja_mal_ubicada_no_cuenta_como_acierto():
    reales = _cajas([("a", *YUGO)])
    predichas = _cajas([("a", 0.9, 0.51, 0.5, 0.02, 0.04)], conf=True)  # IoU 1/3
    assert not evaluacion.emparejar(reales, predichas)["tp"].any()
    assert evaluacion.emparejar(reales, predichas, umbral_iou=0.3)["tp"].all()


def test_la_curva_pr_baja_la_precision_cuando_el_error_es_el_mas_confiable():
    reales = _cajas([("a", *YUGO), ("b", *YUGO)])
    con_error = _cajas([("a", 0.9, *YUGO), ("b", 0.95, 0.1, 0.1, 0.02, 0.04), ("b", 0.5, *YUGO)], conf=True)
    curva = evaluacion.curva_pr(evaluacion.emparejar(reales, con_error), 2)
    assert curva["precision"].round(3).tolist() == [0.0, 0.5, 0.667]
    assert curva["recall"].tolist() == [0.0, 0.5, 1.0]


def test_f_beta_con_beta_chico_pesa_mas_la_precision():
    assert evaluacion.f_beta(0.9, 0.9, 1) == pytest.approx(0.9)
    assert evaluacion.f_beta(1.0, 0.5, 0.5) > evaluacion.f_beta(0.5, 1.0, 0.5)


def test_por_foto_separa_acierto_otro_lugar_y_sin_caja():
    reales = _cajas([("a", *YUGO), ("b", *YUGO), ("c", *YUGO)])
    predichas = _cajas([("a", 0.9, *YUGO), ("b", 0.9, 0.2, 0.2, 0.02, 0.04), ("b", 0.4, *YUGO), ("c", 0.1, *YUGO)], conf=True)
    f = evaluacion.por_foto(reales, predichas, umbral=0.25).set_index("imagen")
    assert f["resultado"].to_dict() == {"a": "acierto", "b": "otro lugar", "c": "sin caja"}
    assert f.loc["a", "error_centro"] == pytest.approx(0)
    assert f.loc["b", "cajas"] == 2


def test_cam24_son_las_18_tomas_anotadas_y_tres_fotos_sin_yugo_quedan_de_fondo(tmp_path):
    fotos = evaluacion.fotos_del_conjunto("cam24")
    assert len(fotos) == 720 and fotos["toma_id"].nunique() == 18
    evaluacion.armar_cam24(tmp_path)
    etiquetas = list((tmp_path / "labels" / "val").glob("*.txt"))
    assert len(list((tmp_path / "images" / "val").iterdir())) == 720 and len(etiquetas) == 720
    assert sum(e.read_text() == "" for e in etiquetas) == 3
