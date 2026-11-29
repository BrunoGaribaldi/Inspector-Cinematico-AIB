import pytest

import src.pipeline
from scripts import simular_flighthub
from servicios.almacen import AlmacenCarpeta, id_de_entrada
from servicios.worker import atender, pendientes
from tests.test_pipeline import SPM, DetectorFalso, crear_video

CLAVE = "entrada/prueba.mp4"


@pytest.fixture
def almacen(tmp_path):
    a = AlmacenCarpeta(tmp_path / "datos")
    a.subir(crear_video(tmp_path / "v.mp4"), CLAVE)
    return a


def procesar_falso(video, salida, umbral, progreso):
    salida.mkdir()
    (salida / "pms.jpg").write_bytes(b"foto")
    (salida / "video.mp4").write_bytes(b"video anotado")
    (salida / "tabla.csv").write_text("cuadro,t\n")
    progreso(0.5)
    return {"spm": 6.0, "imagenes": {"pms": "pms.jpg", "pmi": None}, "video": "video.mp4", "tabla": "tabla.csv"}


def test_un_video_nuevo_queda_procesado_y_deja_de_estar_pendiente(almacen):
    assert pendientes(almacen) == [CLAVE]
    assert atender(almacen, CLAVE, procesar_falso)
    assert almacen.leer_json("salida/prueba/resultado.json")["spm"] == 6.0
    assert almacen.leer_bytes("salida/prueba/pms.jpg") == b"foto"
    assert almacen.leer_bytes("salida/prueba/video.mp4") == b"video anotado"
    assert almacen.leer_bytes("salida/prueba/tabla.csv") == b"cuadro,t\n"
    assert pendientes(almacen) == []


def test_con_el_pipeline_real_y_un_modelo_falso_llega_el_spm(almacen, monkeypatch):
    monkeypatch.setattr(src.pipeline, "cargar_modelo", DetectorFalso)
    assert atender(almacen, CLAVE)
    resultado = almacen.leer_json("salida/prueba/resultado.json")
    assert resultado["spm"] == pytest.approx(SPM, rel=0.02)
    assert almacen.leer_bytes("salida/prueba/pmi.jpg")
    assert almacen.leer_bytes("salida/prueba/tabla.csv")


def test_un_mensaje_repetido_no_vuelve_a_procesar(almacen):
    atender(almacen, CLAVE, procesar_falso)
    assert atender(almacen, CLAVE, lambda *a, **k: pytest.fail("no debía procesar"))


@pytest.mark.parametrize("error, mensaje", [
    (ValueError("No se detectó el yugo en ningún cuadro"), "No se detectó el yugo en ningún cuadro"),
    (RuntimeError("detalle interno"), "Error interno al procesar el video"),
])
def test_un_fallo_deja_el_error_y_se_puede_reintentar(almacen, error, mensaje):
    def falla(*a, **k):
        raise error

    assert not atender(almacen, CLAVE, falla)
    assert almacen.leer_json("salida/prueba/error.json") == {"error": mensaje}
    assert pendientes(almacen) == []
    assert atender(almacen, CLAVE, procesar_falso)
    assert almacen.leer_bytes("salida/prueba/error.json") is None


@pytest.mark.parametrize("clave", ["entrada/notas.txt", "otra/v.mp4", "entrada/sub/v.mp4",
                                   "entrada/con espacio.mp4", "entrada/../v.mp4"])
def test_se_ignora_lo_que_no_es_un_video_de_entrada(almacen, clave):
    assert id_de_entrada(clave) is None
    assert atender(almacen, clave, lambda *a, **k: pytest.fail("no debía procesar"))


def test_el_simulador_deja_el_video_pendiente(tmp_path, monkeypatch):
    monkeypatch.setenv("DATOS", str(tmp_path / "datos"))
    simular_flighthub.main([str(crear_video(tmp_path / "DJI 01.MP4", segundos=1))])
    [clave] = pendientes(AlmacenCarpeta(tmp_path / "datos"))
    assert clave.endswith(".mp4") and id_de_entrada(clave)
