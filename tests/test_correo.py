"""Avisos por correo, con un servidor falso. No se manda nada."""
import smtplib

import pytest

from servicios import correo
from servicios.almacen import AlmacenCarpeta
from servicios.worker import atender
from tests.test_pipeline import crear_video

CLAVE = "entrada/prueba.mp4"


class ServidorFalso:
    enviados = []
    claves = []

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def login(self, usuario, clave):
        self.claves.append(clave)

    def send_message(self, mensaje):
        self.enviados.append(mensaje)


@pytest.fixture
def servidor(monkeypatch):
    ServidorFalso.enviados, ServidorFalso.claves = [], []
    monkeypatch.setattr(smtplib, "SMTP_SSL", ServidorFalso)
    monkeypatch.setenv("CORREO_USUARIO", "envia@ejemplo.com")
    monkeypatch.setenv("CORREO_CLAVE", "abcd efgh ijkl mnop")
    monkeypatch.setenv("CORREO_PARA", "uno@ejemplo.com, dos@ejemplo.com")
    return ServidorFalso


def test_envia_a_los_destinatarios(servidor):
    assert correo.avisar("asunto", "texto")
    [m] = servidor.enviados
    assert (m["Subject"], m["To"]) == ("asunto", "uno@ejemplo.com, dos@ejemplo.com")
    assert servidor.claves == ["abcdefghijklmnop"]


@pytest.mark.parametrize("variable", ["CORREO_USUARIO", "CORREO_CLAVE", "CORREO_PARA"])
def test_sin_configurar_no_envia(servidor, monkeypatch, variable):
    monkeypatch.delenv(variable)
    assert not correo.avisar("asunto", "texto")
    assert servidor.enviados == []


def test_si_el_envio_falla_no_lanza(servidor, monkeypatch):
    def falla(*a, **k):
        raise smtplib.SMTPAuthenticationError(535, b"clave incorrecta")

    monkeypatch.setattr(servidor, "login", falla)
    assert not correo.avisar("asunto", "texto")


def atender_con(tmp_path, procesar):
    """Atiende un video y devuelve los asuntos de los avisos."""
    almacen = AlmacenCarpeta(tmp_path / "datos")
    almacen.subir(crear_video(tmp_path / "v.mp4", segundos=1), CLAVE)
    avisos = []
    atender(almacen, CLAVE, procesar, avisar=lambda asunto, texto, html: avisos.append((asunto, texto)))
    return avisos


@pytest.mark.parametrize("veredicto, cantidad", [("apto", 0), ("revisar", 0), ("no_sirve", 1)])
def test_el_worker_avisa_solo_si_el_video_no_sirve(tmp_path, veredicto, cantidad):
    def procesar(*a, **k):
        return {"spm": None, "veredicto": veredicto, "avisos": ["motivo de prueba"], "imagenes": {}}

    avisos = atender_con(tmp_path, procesar)
    assert len(avisos) == cantidad
    if avisos:
        assert "no sirve" in avisos[0][0] and "motivo de prueba" in avisos[0][1]


def test_el_worker_avisa_si_falla_el_procesamiento(tmp_path):
    def falla(*a, **k):
        raise ValueError("No se puede leer el video")

    [(asunto, texto)] = atender_con(tmp_path, falla)
    assert "Falló" in asunto and "No se puede leer el video" in texto


def test_el_aviso_lleva_fecha_datos_y_enlace(servidor, monkeypatch):
    monkeypatch.setenv("WEB_URL", "http://web.ejemplo:8090/")
    resultado = {"duracion_s": 62.4, "cuadros_detectados_pct": 12.0}
    assert correo.avisar(*correo.redactar("TESTEO_MVP-20261126-103000-4a3f01", ["motivo <raro>"], resultado))
    [m] = servidor.enviados
    assert "26/11/2026 10:30" in m["Subject"]
    texto = m.get_body(("plain",)).get_content()
    html = m.get_body(("html",)).get_content()
    enlace = "http://web.ejemplo:8090/?inspeccion=TESTEO_MVP-20261126-103000-4a3f01"
    assert enlace in texto and enlace in html
    assert "62 s" in texto and "12 %" in texto
    assert "motivo &lt;raro&gt;" in html and "<raro>" not in html


def test_sin_fecha_en_el_id_ni_web_configurada_tambien_se_redacta(monkeypatch):
    monkeypatch.delenv("WEB_URL", raising=False)
    asunto, texto, html = correo.redactar("prueba", ["x"])
    assert asunto == "[Inspección AIB] Falló el procesamiento del video"
    assert "Video recibido" not in texto and "<a " not in html
