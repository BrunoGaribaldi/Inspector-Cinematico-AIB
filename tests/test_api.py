import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from servicios import api
from servicios.almacen import AlmacenCarpeta
from servicios.worker import atender, pendientes
from tests.test_pipeline import crear_video
from tests.test_worker import procesar_falso


@pytest.fixture
def datos(tmp_path):
    return AlmacenCarpeta(tmp_path / "datos")


@pytest.fixture
def cliente(datos):
    api.app.dependency_overrides[api.almacen] = lambda: datos
    yield TestClient(api.app, raise_server_exceptions=False)
    api.app.dependency_overrides.clear()


@pytest.fixture
def video(tmp_path):
    return crear_video(tmp_path / "v.mp4", segundos=1).read_bytes()


def subir(cliente, contenido, nombre="v.mp4"):
    return cliente.post("/api/inspecciones", files={"archivo": (nombre, contenido)})


def test_salud(cliente):
    assert cliente.get("/api/salud").json() == {"estado": "ok"}


def test_un_video_pasa_de_en_cola_a_listo(cliente, datos, video):
    respuesta = subir(cliente, video)
    assert respuesta.status_code == 202
    ruta = f"/api/inspecciones/{respuesta.json()['id']}"
    assert cliente.get(ruta).json()["estado"] == "en_cola"
    assert cliente.get(f"{ruta}/imagenes/pms").status_code == 404
    assert cliente.get(f"{ruta}/video").status_code == 404

    atender(datos, pendientes(datos)[0], procesar_falso)

    assert cliente.get(ruta).json()["resultado"]["spm"] == 6.0
    [fila] = cliente.get("/api/inspecciones").json()
    assert (fila["estado"], fila["spm"]) == ("listo", 6.0) and "resultado" not in fila
    assert cliente.get(f"{ruta}/imagenes/pms").content == b"foto"
    assert cliente.get(f"{ruta}/imagenes/pmi").status_code == 404
    assert cliente.get(f"{ruta}/imagenes/otra").status_code == 422
    parte = cliente.get(f"{ruta}/video", headers={"Range": "bytes=0-4"})
    assert (parte.status_code, parte.content) == (206, b"video")


def test_un_fallo_se_informa_en_el_estado(cliente, datos, video):
    ruta = f"/api/inspecciones/{subir(cliente, video).json()['id']}"

    def falla(*a, **k):
        raise ValueError("No se detectó el yugo en ningún cuadro")

    atender(datos, pendientes(datos)[0], falla)
    estado = cliente.get(ruta).json()
    assert estado["estado"] == "error" and "yugo" in estado["error"]


@pytest.mark.parametrize("nombre, contenido", [("notas.txt", b"hola"), ("v.mp4", b"no soy un video"), ("v.mp4", b"")])
def test_lo_que_no_es_un_video_da_400_y_no_se_guarda(cliente, datos, nombre, contenido):
    assert subir(cliente, contenido, nombre).status_code == 400
    assert datos.listar("entrada") == []


@pytest.mark.parametrize("margen", [0, 1024 ** 2])
def test_un_video_demasiado_grande_da_413(cliente, datos, video, monkeypatch, margen):
    monkeypatch.setattr(api, "MAXIMO_BYTES", 100)
    monkeypatch.setattr(api, "MARGEN_FORMULARIO", margen)  # sin margen corta la cabecera; con margen, la lectura
    assert subir(cliente, video).status_code == 413
    assert datos.listar("entrada") == []


def test_sin_archivo_da_422(cliente):
    assert cliente.post("/api/inspecciones").status_code == 422


@pytest.mark.parametrize("id_", ["no-existe", "..", "a b"])
def test_una_inspeccion_que_no_existe_da_404(cliente, id_):
    assert cliente.get(f"/api/inspecciones/{id_}").status_code == 404


def test_si_el_almacenamiento_falla_da_503(cliente, datos, monkeypatch):
    def falla(prefijo):
        raise OSError("disco caído")

    monkeypatch.setattr(datos, "listar", falla)
    assert cliente.get("/api/inspecciones").status_code == 503
