import cv2
import numpy as np
import pytest

import src.pipeline
from src.pipeline import procesar
from src.pipeline.deteccion import leer_posiciones

FPS, SPM, CENTRO, AMPLITUD = 30, 6, 240, 100


class Lista(list):
    def tolist(self):
        return list(self)


class ModeloFalso:
    """Encuentra el cuadrado blanco del video de prueba."""

    def predict(self, cuadro, **_):
        filas, columnas = np.nonzero(cuadro[:, :, 0] > 128)
        cajas = Lista([[columnas.min(), filas.min(), columnas.max() + 1, filas.max() + 1]] if len(filas) else [])
        boxes = type("Boxes", (), {"xyxy": cajas, "conf": Lista([0.9] * len(cajas))})
        return [type("Resultado", (), {"boxes": boxes})]


def crear_video(ruta, segundos=30, con_yugo=True):
    escritor = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 480))
    for i in range(segundos * FPS):
        cuadro = np.zeros((480, 640, 3), np.uint8)
        if con_yugo:
            y = int(round(CENTRO + AMPLITUD * np.sin(2 * np.pi * SPM / 60 * i / FPS)))
            cuadro[y - 20:y + 20, 300:340] = 255
        escritor.write(cuadro)
    escritor.release()
    return ruta


@pytest.fixture(autouse=True)
def sin_gpu(monkeypatch):
    monkeypatch.setattr(src.pipeline, "cargar_modelo", ModeloFalso)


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
    anotado = cv2.VideoCapture(str(tmp_path / "salida" / r["video"]))
    assert anotado.get(cv2.CAP_PROP_FRAME_COUNT) == 30 * FPS / 3
    assert anotado.get(cv2.CAP_PROP_FPS) == pytest.approx(FPS / 3)  # dura lo mismo que el original
    azul, verde, rojo = anotado.read()[1][CENTRO - 20, 320].astype(int)  # borde superior de la caja
    assert rojo > 150 and rojo > azul + 50
    anotado.release()


def test_mide_cuanto_se_mueve_la_camara_en_vertical(tmp_path):
    fondo = np.random.default_rng(42).integers(0, 90, (60, 80), np.uint8)  # sin pixeles que el modelo falso tome por yugo
    fondo = cv2.cvtColor(cv2.resize(fondo, (640, 520), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    escritor = cv2.VideoWriter(str(tmp_path / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 480))
    for i in range(90):
        desde = 40 - min(i, 40)  # el fondo baja 1 px por cuadro hasta los 40
        escritor.write(fondo[desde:desde + 480])
    escritor.release()
    camara = leer_posiciones(tmp_path / "v.mp4", ModeloFalso())["camara_y"]
    assert camara[0] == 0 and camara[-1] == pytest.approx(40, abs=2)


def test_un_archivo_que_no_es_video_es_un_error(tmp_path):
    (tmp_path / "v.mp4").write_text("esto no es un video")
    with pytest.raises(ValueError, match="leer"):
        procesar(tmp_path / "v.mp4", tmp_path)


def test_un_video_sin_yugo_no_sirve_pero_queda_el_video_para_revisarlo(tmp_path):
    r = procesar(crear_video(tmp_path / "v.mp4", segundos=2, con_yugo=False), tmp_path / "salida")
    assert r["veredicto"] == "no_sirve" and r["imagenes"] == {"pms": None, "pmi": None}
    assert (tmp_path / "salida" / r["video"]).stat().st_size > 0
