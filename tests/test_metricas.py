import numpy as np
import pytest

from src.pipeline.metricas import calcular_metricas

FPS = 10


def senal(duracion=60, spm=6, amplitud=100, ruido=0.0, fase=0.0):
    """Yugo de 40 px de alto oscilando alrededor de y=1000."""
    t = np.arange(0, duracion, 1 / FPS)
    rng = np.random.default_rng(42)
    y = 1000 + amplitud * np.sin(2 * np.pi * spm / 60 * t + fase) + rng.normal(0, ruido, len(t))
    return t, y, np.full(len(t), 40.0), np.zeros(len(t))


@pytest.mark.parametrize("spm", [1.5, 3, 6, 12])
def test_recupera_spm_y_carrera_de_una_senal_conocida(spm):
    r = calcular_metricas(*senal(duracion=120, spm=spm, ruido=2, fase=1.0))
    assert r["spm"] == pytest.approx(spm, rel=0.02)
    assert r["carrera_px"] == pytest.approx(200, rel=0.04)
    assert r["avisos"] == []


def test_el_punto_muerto_superior_es_el_minimo_de_y_y_arriba_es_positivo():
    t, y, alto, camara = senal()
    r = calcular_metricas(t, y, alto, camara)
    assert r["pms_px"] < r["pmi_px"]
    assert np.interp(r["t_pms"], t, y) == pytest.approx(900, abs=3)
    assert np.interp(r["t_pms"], r["series"]["t"], r["series"]["posicion"]) == pytest.approx(200, abs=5)


def test_la_velocidad_maxima_coincide_con_la_teorica():
    r = calcular_metricas(*senal(spm=6, amplitud=100))
    assert max(r["series"]["velocidad"]) == pytest.approx(100 * 2 * np.pi * 0.1, rel=0.05)


def test_equipo_detenido_no_informa_spm():
    r = calcular_metricas(*senal(amplitud=0, ruido=2))
    assert r["spm"] is None and r["carrera_px"] is None
    assert any("detenido" in a for a in r["avisos"])


def test_video_corto_para_un_bombeo_lento_no_informa_spm():
    r = calcular_metricas(*senal(duracion=15, spm=2))
    assert r["spm"] is None
    assert any("más largo" in a for a in r["avisos"])


def test_un_hueco_largo_avisa_y_no_altera_el_spm():
    t, y, alto, camara = senal(duracion=120)
    y[300:370] = alto[300:370] = np.nan
    r = calcular_metricas(t, y, alto, camara)
    assert r["spm"] == pytest.approx(6, rel=0.02)
    assert any("sin detectar" in a for a in r["avisos"])


def test_poca_deteccion_avisa():
    t, y, alto, camara = senal(duracion=120)
    for v in (y, alto):
        v[np.arange(len(t)) % 5 < 3] = np.nan
    assert any("40 %" in a for a in calcular_metricas(t, y, alto, camara)["avisos"])


@pytest.mark.parametrize("salto, avisa", [(5, False), (40, True)])
def test_avisa_si_la_camara_se_mueve_en_vertical_mas_del_5_por_ciento_de_la_carrera(salto, avisa):
    t, y, alto, camara = senal()
    camara[300:] += salto
    assert any("cámara" in a for a in calcular_metricas(t, y, alto, camara)["avisos"]) == avisa


def test_un_cambio_de_zoom_avisa():
    t, y, alto, camara = senal()
    alto[300:] *= 1.5
    assert any("zoom" in a for a in calcular_metricas(t, y, alto, camara)["avisos"])


@pytest.mark.parametrize("fase", [-0.76, 2.38])  # la primera pasada por la mitad, subiendo o bajando
def test_con_un_solo_ciclo_estima_el_spm_por_la_mitad_del_recorrido(fase):
    # 55 s a 1,45 SPM: ciclos de 41 s y un solo punto muerto de cada tipo
    r = calcular_metricas(*senal(duracion=55, spm=1.45, ruido=1, fase=fase))
    assert r["spm"] == pytest.approx(1.45, rel=0.02)
    assert any("estimado" in a for a in r["avisos"])


def test_sin_dos_pasadas_en_el_mismo_sentido_no_estima():
    # Se ven los dos puntos muertos, pero el yugo no llega a repetir un recorrido
    r = calcular_metricas(*senal(duracion=40, spm=1.45, fase=0.3))
    assert r["carrera_px"] == pytest.approx(200, rel=0.04)
    assert r["spm"] is None and any("más largo" in a for a in r["avisos"])


def test_sin_detecciones_es_un_error():
    vacio = np.full(100, np.nan)
    with pytest.raises(ValueError):
        calcular_metricas(np.arange(100) / FPS, vacio, vacio, np.zeros(100))


def test_una_sola_deteccion_no_rompe():
    t, y, alto, camara = senal()
    for v in (y, alto):
        v[1:] = np.nan
    assert calcular_metricas(t, y, alto, camara)["spm"] is None
