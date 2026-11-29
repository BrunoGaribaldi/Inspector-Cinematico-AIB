"""Avisa por correo cuando una inspección falla. Sin configurar, no hace nada.

    CORREO_USUARIO   cuenta de Gmail que envía
    CORREO_CLAVE     contraseña de aplicación de esa cuenta
    CORREO_PARA      destinatarios, separados por coma
    WEB_URL          dirección de la web, para el enlace del correo

    python -m servicios.correo     manda un correo de prueba
"""
import logging
import os
import re
import smtplib
import sys
from datetime import datetime
from email.message import EmailMessage
from html import escape

SERVIDOR, PUERTO = "smtp.gmail.com", 465
log = logging.getLogger("worker")


def _fecha(id_):
    """Los id llevan la fecha y la hora en que llegó el video: TESTEO_MVP-20261126-103000-4a3f01."""
    m = re.search(r"\d{8}-\d{6}", id_)
    try:
        return f"{datetime.strptime(m.group(), '%Y%m%d-%H%M%S'):%d/%m/%Y %H:%M}" if m else None
    except ValueError:
        return None


def redactar(id_, motivos, resultado=None):
    """Asunto, texto y HTML del aviso. Sin `resultado`, el procesamiento falló."""
    if resultado is None:
        titulo = "Falló el procesamiento del video"
        consejo = "Comprobar que el archivo sea un video válido y volver a subirlo."
    else:
        titulo = "El video no sirve para la inspección"
        consejo = ("Revisar el video en la web y, si hace falta, volver a grabarlo: vista lateral, "
                   "dron quieto, el yugo siempre en cuadro y al menos dos ciclos completos.")
    fecha = _fecha(id_)
    datos = [("Video recibido", fecha), ("Inspección", id_)]
    if resultado and "duracion_s" in resultado:
        datos += [("Duración", f"{resultado['duracion_s']:.0f} s"),
                  ("Cuadros con yugo", f"{resultado['cuadros_detectados_pct']:.0f} %")]
    datos = [(nombre, valor) for nombre, valor in datos if valor]
    base = os.environ.get("WEB_URL", "").strip().rstrip("/")
    enlace = f"{base}/?inspeccion={id_}" if base else None

    asunto = f"[Inspección AIB] {titulo}" + (f" · {fecha}" if fecha else "")
    texto = "\n".join([titulo, "", *(f"{n}: {v}" for n, v in datos), "", "Motivos:",
                       *(f"- {m}" for m in motivos), "", f"Qué hacer: {consejo}",
                       *(["", f"Ver en la web: {enlace}"] if enlace else [])])

    filas = "".join(f'<tr><td style="padding:4px 16px 4px 0;color:#646c78">{escape(n)}</td>'
                    f'<td style="padding:4px 0;font-weight:600">{escape(v)}</td></tr>' for n, v in datos)
    puntos = "".join(f'<li style="margin-bottom:6px">{escape(m)}</li>' for m in motivos)
    boton = (f'<p style="margin:24px 0 0"><a href="{escape(enlace)}" style="display:inline-block;'
             'background:#16191d;color:#ffffff;text-decoration:none;padding:12px 20px;border-radius:6px;'
             'font-weight:600">Ver la inspección</a></p>') if enlace else ""
    html = f"""\
<div style="background:#f3f4f6;padding:24px 12px;font-family:Arial,Helvetica,sans-serif;color:#16191d">
  <div style="max-width:560px;margin:0 auto;background:#ffffff;border:1px solid #dde0e5;border-radius:8px;overflow:hidden">
    <div style="background:#16191d;color:#ffffff;padding:14px 24px;border-bottom:4px solid #f2b33d;font-weight:700">Inspecciones de AIB</div>
    <div style="background:#d7322b;color:#ffffff;padding:16px 24px;font-size:18px;font-weight:700">{escape(titulo)}</div>
    <div style="padding:20px 24px 24px;font-size:14px;line-height:1.5">
      <table style="border-collapse:collapse;font-size:14px">{filas}</table>
      <h3 style="font-size:15px;margin:20px 0 8px">Motivos</h3>
      <ul style="margin:0;padding-left:20px">{puntos}</ul>
      <h3 style="font-size:15px;margin:20px 0 8px">Qué hacer</h3>
      <p style="margin:0">{escape(consejo)}</p>{boton}
    </div>
  </div>
</div>
"""
    return asunto, texto, html


def avisar(asunto, texto, html=None):
    """Devuelve True si el correo salió. Nunca lanza: un aviso que falla no puede perder un resultado."""
    usuario, clave, para = (os.environ.get(v, "").strip()
                            for v in ("CORREO_USUARIO", "CORREO_CLAVE", "CORREO_PARA"))
    if not (usuario and clave and para):
        return False
    try:
        mensaje = EmailMessage()
        mensaje["Subject"], mensaje["From"], mensaje["To"] = asunto, usuario, para
        mensaje.set_content(texto)
        if html:
            mensaje.add_alternative(html, subtype="html")
        with smtplib.SMTP_SSL(SERVIDOR, PUERTO, timeout=20) as smtp:
            smtp.login(usuario, clave.replace(" ", ""))  # Google la muestra en grupos de cuatro
            smtp.send_message(mensaje)
    except Exception as e:
        log.error("No se pudo mandar el correo: %s", e)
        return False
    log.info("Correo enviado: %s", asunto)
    return True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not avisar("Prueba de avisos de inspecciones", "Si te llegó esto, los avisos funcionan."):
        sys.exit("No se envió. Revisar CORREO_USUARIO, CORREO_CLAVE y CORREO_PARA.")
