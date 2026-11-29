"""Dónde viven los videos y los resultados. En modo local es una carpeta; con MODO=s3, ver servicios/aws.py.

    entrada/<id>.<ext>                         el video que llega
    salida/<id>/estado.json                    avance mientras se procesa
    salida/<id>/resultado.json, pms.jpg, ...   el resultado
    salida/<id>/error.json                     si falló
"""
import json
import os
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path

EXTENSIONES = {".mp4", ".mov", ".avi", ".mkv"}
ID_VALIDO = re.compile(r"[A-Za-z0-9_-]{1,100}")
# Con S3 solo se procesan los videos con este nombre: los buckets pueden tener videos de otro sistema
MARCA = "TESTEO_MVP"


def nueva_clave_entrada(extension):
    """La marca y la fecha, para que las inspecciones queden ordenadas."""
    return f"entrada/{MARCA}-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}{extension.lower()}"


def id_de_entrada(clave):
    """El id de la inspección, o None si la clave no es un video de entrada."""
    ruta = Path(clave)
    if ruta.parent.as_posix() != "entrada" or ruta.suffix.lower() not in EXTENSIONES:
        return None
    return ruta.stem if ID_VALIDO.fullmatch(ruta.stem) else None


class AlmacenCarpeta:
    def __init__(self, raiz):
        self.raiz = Path(raiz)

    def listar(self, prefijo):
        carpeta = self.raiz / prefijo
        return sorted(p.relative_to(self.raiz).as_posix() for p in carpeta.rglob("*")
                      if p.is_file() and not p.name.startswith("."))

    def _escribir(self, clave, escribir):
        # Se escribe aparte y se renombra, para que nadie lea un archivo a medias
        destino = self.raiz / clave
        destino.parent.mkdir(parents=True, exist_ok=True)
        parcial = destino.with_name(f".{destino.name}.{uuid.uuid4().hex}")
        try:
            escribir(parcial)
            os.replace(parcial, destino)
        finally:
            parcial.unlink(missing_ok=True)

    def subir(self, origen, clave):
        """Devuelve la clave con la que quedó guardado."""
        self._escribir(clave, lambda parcial: shutil.copyfile(origen, parcial))
        return clave

    def descargar(self, clave, destino):
        shutil.copyfile(self.raiz / clave, destino)

    def ruta(self, clave):
        """El archivo en disco, para servirlo por partes, o None si no está."""
        archivo = self.raiz / clave
        return archivo if archivo.is_file() else None

    def leer_bytes(self, clave):
        try:
            return (self.raiz / clave).read_bytes()
        except FileNotFoundError:
            return None

    def leer_json(self, clave):
        datos = self.leer_bytes(clave)
        return None if datos is None else json.loads(datos)

    def escribir_json(self, clave, datos):
        texto = json.dumps(datos, ensure_ascii=False, allow_nan=False)
        self._escribir(clave, lambda parcial: parcial.write_text(texto, encoding="utf-8"))

    def borrar(self, clave):
        (self.raiz / clave).unlink(missing_ok=True)


def crear_almacen():
    modo = os.environ.get("MODO", "local")
    if modo == "s3":
        from servicios.aws import crear_almacen_s3  # el modo local no necesita boto3
        return crear_almacen_s3()
    if modo != "local":
        raise ValueError(f"MODO={modo} no está disponible: usar local o s3")
    return AlmacenCarpeta(os.environ.get("DATOS", "data/inspecciones"))
