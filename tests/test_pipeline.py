import cv2
import numpy as np
import pandas as pd
import pytest

import src.pipeline
from src.hibrido import COLUMNAS
from src.pipeline import procesar
from src.pipeline.deteccion import COLOR, leer_posiciones

FPS, SPM, CENTRO, AMPLITUD = 30, 6, 240, 100
# El yugo es un cuadrado claro con textura: claro para que el detector falso lo encuentre, y con textura para que la
# plantilla del híbrido tenga algo que seguir (en un cuadrado liso matchTemplate da lo mismo en todos lados)
YUGO = cv2.resize(np.random.default_rng(7).integers(150, 256, (8, 8, 3), np.uint8), (40, 40),
                  interpolation=cv2.INTER_NEAREST)


def altura(i):
    return CENTRO + AMPLITUD * np.sin(2 * np.pi * SPM / 60 * i / FPS)


class DetectorFalso:
    """Hace de YOLO: encuentra el cuadrado claro del video de prueba."""
    descripcion = {"pesos": "falso"}

    def mejor_caja(self, cuadro):
        filas, columnas = np.nonzero(cuadro[:, :, 0] > 128)
        if not len(filas):
            return 0.0, None
        x1, y1, x2, y2 = columnas.min(), filas.min(), columnas.max() + 1, filas.max() + 1
        return 0.9, ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)


def crear_video(ruta, segundos=30, con_yugo=True):
    escritor = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 480))
    for i in range(segundos * FPS):
        cuadro = np.zeros((480, 640, 3), np.uint8)
        if con_yugo:
            y = int(round(altura(i)))
            cuadro[y - 20:y + 20, 300:340] = YUGO
        escritor.write(cuadro)
    escritor.release()
    return ruta


@pytest.fixture(autouse=True)
def sin_gpu(monkeypatch):
    monkeypatch.setattr(src.pipeline, "cargar_modelo", DetectorFalso)


def color_del_borde(cuadro, fila):
    """El color del borde superior de la caja, en la columna del centro."""
    return cuadro[int(fila), 320].astype(int)


def test_procesar_mide_un_video_y_guarda_los_cuadros(tmp_path):
    avances = []
    r = procesar(crear_video(tmp_path / "v.mp4"), tmp_path / "salida", progreso=avances.append)
    assert r["spm"] == pytest.approx(SPM, rel=0.02)
    assert r["carrera_px"] == pytest.approx(2 * AMPLITUD, rel=0.04)
    assert r["duracion_s"] == pytest.approx(30)
    assert r["avisos"] == [] and r["veredicto"] == "apto" and "t_pms" not in r
    assert avances == sorted(avances) and avances[-1] > 0.95
    for nombre in ("pms.jpg", "pmi.jpg"):
        assert cv2.imread(str(tmp_path / "salida" / nombre)) is not None
    assert r["tabla"] == "tabla.csv"


def test_hay_una_posicion_por_cuadro_y_queda_en_la_tabla(tmp_path):
    r = procesar(crear_video(tmp_path / "v.mp4", segundos=10), tmp_path / "salida")
    tabla = pd.read_csv(tmp_path / "salida" / r["tabla"])
    assert list(tabla.columns) == [*COLUMNAS, "camara_y", "y_fina"] and len(tabla) == 10 * FPS
    assert (tabla.estado != "sin_deteccion").all()
    # YOLO corre en 1 de cada 5 cuadros y la plantilla sigue al yugo en los otros 4
    assert set(tabla.estado[tabla.cuadro % 5 == 0]) == {"yolo"} and set(tabla.estado[tabla.cuadro % 5 != 0]) == {"plantilla"}
    assert np.abs(tabla.y - altura(tabla.cuadro)).max() < 2
    assert (tabla.camara_y == 0).all()
    # la posición fina no toca la del híbrido, va en su columna
    assert r["posicion"]["metodo"] == "recortes" and np.std(tabla.y_fina - altura(tabla.cuadro)) < 0.5


@pytest.mark.parametrize("error, motivo", [(src.pipeline.deteccion.posicion.NoSePuede("tardaba demasiado"), "tardaba demasiado"),
                                           (RuntimeError("detalle interno"), "error interno")])
def test_si_la_posicion_fina_falla_la_inspeccion_sale_igual(tmp_path, monkeypatch, error, motivo):
    def medir(*a, **k):
        raise error

    video = crear_video(tmp_path / "v.mp4")
    con = procesar(video, tmp_path / "con")
    monkeypatch.setattr(src.pipeline.deteccion.posicion, "medir", medir)
    sin = procesar(video, tmp_path / "sin")
    assert sin["posicion"] == {"metodo": None, "motivo": motivo}
    for clave in ("spm", "carrera_px", "pms_px", "pmi_px", "avisos", "veredicto"):
        assert sin[clave] == con[clave]
    assert len(sin["series"]["aceleracion"]) == len(con["series"]["aceleracion"])


def test_el_video_anotado_tiene_todos_los_cuadros_y_un_color_por_detector(tmp_path):
    r = procesar(crear_video(tmp_path / "v.mp4", segundos=2), tmp_path / "salida")
    tabla = pd.read_csv(tmp_path / "salida" / r["tabla"])
    anotado = cv2.VideoCapture(str(tmp_path / "salida" / r["video"]))
    assert anotado.get(cv2.CAP_PROP_FRAME_COUNT) == 2 * FPS
    assert anotado.get(cv2.CAP_PROP_FPS) == pytest.approx(FPS)
    cuadros = [anotado.read()[1] for _ in range(2)]
    anotado.release()
    for i, estado in enumerate(("yolo", "plantilla")):
        fila = tabla.iloc[i]
        assert fila.estado == estado
        azul, _, rojo = color_del_borde(cuadros[i], fila.y - fila.h / 2)
        esperado_azul, _, esperado_rojo = COLOR[estado]
        assert abs(azul - esperado_azul) < 50 and abs(rojo - esperado_rojo) < 50


def test_mide_cuanto_se_mueve_la_camara_en_vertical(tmp_path):
    fondo = np.random.default_rng(42).integers(0, 90, (60, 80), np.uint8)  # sin pixeles que el modelo falso tome por yugo
    fondo = cv2.cvtColor(cv2.resize(fondo, (640, 520), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    escritor = cv2.VideoWriter(str(tmp_path / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 480))
    for i in range(90):
        desde = 40 - min(i, 40)  # el fondo baja 1 px por cuadro hasta los 40
        escritor.write(fondo[desde:desde + 480])
    escritor.release()
    camara = leer_posiciones(tmp_path / "v.mp4", DetectorFalso())["camara_y"]
    assert len(camara) == 90  # se mide en 1 de cada 3 cuadros y se interpola en el resto
    assert camara[0] == 0 and camara[-1] == pytest.approx(40, abs=2)
    assert camara[20] == pytest.approx(20, abs=2)


def test_un_archivo_que_no_es_video_es_un_error(tmp_path):
    (tmp_path / "v.mp4").write_text("esto no es un video")
    with pytest.raises(ValueError, match="leer"):
        procesar(tmp_path / "v.mp4", tmp_path)


def test_un_video_sin_yugo_no_sirve_pero_queda_el_video_para_revisarlo(tmp_path):
    r = procesar(crear_video(tmp_path / "v.mp4", segundos=2, con_yugo=False), tmp_path / "salida")
    assert r["veredicto"] == "no_sirve" and r["imagenes"] == {"pms": None, "pmi": None}
    assert (tmp_path / "salida" / r["video"]).stat().st_size > 0
