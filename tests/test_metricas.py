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


def test_sin_detecciones_el_video_no_sirve():
    vacio = np.full(100, np.nan)
    r = calcular_metricas(np.arange(100) / FPS, vacio, vacio, np.zeros(100))
    assert r["veredicto"] == "no_sirve" and r["spm"] is None and r["series"]["t"] == []
    assert any("no lo reconoce" in a for a in r["avisos"])


def con_huecos(*tramos, **opciones):
    """Una señal sin detección en cada (desde, hasta), en segundos."""
    t, y, alto, camara = senal(**opciones)
    for desde, hasta in tramos:
        for v in (y, alto):
            v[(t >= desde) & (t < hasta)] = np.nan
    return t, y, alto, camara


# Con spm=6 y fase 0, los ciclos duran 10 s: y máxima (PMI) en 2,5 s y mínima (PMS) en 7,5 s


def test_sin_avisos_el_video_es_apto():
    assert calcular_metricas(*senal())["veredicto"] == "apto"


@pytest.mark.parametrize("duracion_hueco, veredicto", [(0.4, "apto"), (0.8, "revisar")])
def test_un_hueco_se_tolera_hasta_medio_segundo(duracion_hueco, veredicto):
    r = calcular_metricas(*con_huecos((20, 20 + duracion_hueco)))  # a mitad de recorrido
    assert r["veredicto"] == veredicto
    assert r["spm"] == pytest.approx(6, rel=0.02) and r["carrera_px"] == pytest.approx(200, rel=0.04)


def test_un_extremo_tapado_no_achica_la_carrera():
    # Tapa por completo uno de los seis puntos más altos
    r = calcular_metricas(*con_huecos((26, 29)))
    assert r["carrera_px"] == pytest.approx(200, rel=0.04)
    assert r["spm"] == pytest.approx(6, rel=0.02)
    assert r["veredicto"] == "revisar"


def test_con_todos_los_puntos_altos_tapados_no_sirve():
    r = calcular_metricas(*con_huecos(*[(c + 6.5, c + 8.5) for c in range(0, 60, 10)]))
    assert r["veredicto"] == "no_sirve" and r["carrera_px"] is None
    assert any("sin huecos" in a for a in r["avisos"])


def test_un_ciclo_tapado_entero_no_duplica_el_periodo():
    # Quedan tres períodos posibles y uno incluye un ciclo que no se vio
    r = calcular_metricas(*con_huecos((9, 21), duracion=40))
    assert r["spm"] == pytest.approx(6, rel=0.02)


def test_una_sola_deteccion_no_rompe():
    t, y, alto, camara = senal()
    for v in (y, alto):
        v[1:] = np.nan
    assert calcular_metricas(t, y, alto, camara)["spm"] is None


def test_la_aceleracion_maxima_coincide_con_la_teorica():
    r = calcular_metricas(*senal(spm=6, amplitud=100))
    # también en las puntas, donde la ventana del suavizado no estaría completa
    assert np.max(np.abs(r["series"]["aceleracion"])) == pytest.approx(100 * (2 * np.pi * 0.1) ** 2, rel=0.05)
    assert 0.3 < r["series"]["t"][0] < 0.7 and 59.2 < r["series"]["t"][-1] < 59.7


def test_con_la_posicion_fina_las_series_salen_de_ella_y_las_medidas_no_cambian():
    t, limpia, alto, camara = senal(duracion=60, spm=6)
    camara = 8 * np.sin(2 * np.pi * t / 7)  # un vaivén del dron
    y = limpia + camara + np.random.default_rng(1).normal(0, 1.5, len(t))
    sin, con = calcular_metricas(t, y, alto, camara), calcular_metricas(t, y, alto, camara, limpia)
    verdad = 100 * (2 * np.pi * 0.1) ** 2 * np.sin(2 * np.pi * 0.1 * np.array(sin["series"]["t"]))  # arriba positivo
    error = lambda r: np.std(np.array(r["series"]["aceleracion"]) - verdad)
    assert error(con) < 0.2 * error(sin)
    assert np.median(np.sort(con["series"]["posicion"])[:20]) == pytest.approx(0, abs=1)  # el cero sigue en el PMI
    for clave in ("spm", "carrera_px", "pms_px", "pmi_px", "avisos", "veredicto"):
        assert con[clave] == sin[clave]


def test_una_posicion_fina_con_poca_cobertura_no_se_usa():
    t, y, alto, camara = senal()
    fina = np.where(np.arange(len(t)) % 2 == 0, y + 50, np.nan)  # la mitad de los cuadros
    assert calcular_metricas(t, y, alto, camara, fina)["series"] == calcular_metricas(t, y, alto, camara)["series"]
    nada = np.full(len(t), np.nan)
    assert calcular_metricas(t, y, alto, camara, nada)["series"] == calcular_metricas(t, y, alto, camara)["series"]
