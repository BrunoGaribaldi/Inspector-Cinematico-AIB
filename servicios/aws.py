"""S3 como almacenamiento y SQS como aviso de que llegó un video.

Los videos se leen de un bucket y los resultados se escriben en otro. Todo queda bajo un prefijo propio,
y como videos de entrada solo valen los que empiezan con la marca de prueba, porque esos buckets pueden
estar en uso por otro sistema.

Con COLA_DEMO_URL, cada video subido se anuncia en esa cola con el mismo formato que un aviso de S3, así
no hace falta tocar los avisos del bucket. Solo se aceptan colas propias, cuyo nombre empieza con "demo".

Los videos de entrada nunca se guardan como .mp4: el bucket de entrada avisa a la cola de otro sistema por
cada .mp4 nuevo, en cualquier carpeta. Se suben como .mov, que tiene adentro el mismo video.
"""
import json
import logging
import mimetypes
import os
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote_plus, unquote_plus

import boto3
from boto3.exceptions import Boto3Error
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from servicios.almacen import MARCA

ESPERA_SQS_S = 20  # long polling
VISIBILIDAD_S = 600  # el mensaje queda oculto mientras se procesa
ENLACE_VALIDO_S = 3600
log = logging.getLogger("worker")


def _es_de_prueba(clave):
    """False para un video de entrada que no lleva la marca. El resto de las claves las escribe el sistema."""
    return clave.split("/")[0] != "entrada" or Path(clave).name.startswith(MARCA)


def validar_cola(url):
    """Leer o escribir en la cola de otro sistema le quita o le agrega mensajes."""
    nombre = url.rstrip("/").rsplit("/", 1)[-1]
    if not nombre.startswith("demo"):
        raise ValueError(f"La cola «{nombre}» no es de la demo: su nombre tiene que empezar con «demo»")
    return url


@contextmanager
def _errores_de_aws():
    """El resto del sistema trata los fallos del almacenamiento como OSError."""
    try:
        yield
    except (BotoCoreError, ClientError, Boto3Error) as e:
        raise OSError(str(e)) from e


class AlmacenS3:
    def __init__(self, bucket_entrada, bucket_salida, prefijo, cliente=None, cola=None):
        if not prefijo.strip("/"):
            raise ValueError("Falta el prefijo: no se trabaja sobre la raíz de un bucket")
        if bucket_entrada == bucket_salida:
            raise ValueError("Los resultados no pueden ir al bucket de entrada: sus .mp4 dispararían avisos")
        self.bucket_entrada, self.bucket_salida = bucket_entrada, bucket_salida
        self.prefijo = prefijo.strip("/") + "/"
        self.cola = validar_cola(cola) if cola else None
        self.s3 = cliente or boto3.client(
            "s3", config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}))

    def _donde(self, clave):
        bucket = self.bucket_entrada if clave.split("/")[0] == "entrada" else self.bucket_salida
        return {"Bucket": bucket, "Key": self.prefijo + clave}

    def listar(self, carpeta):
        donde = self._donde(carpeta)
        with _errores_de_aws():
            paginas = self.s3.get_paginator("list_objects_v2").paginate(
                Bucket=donde["Bucket"], Prefix=donde["Key"] + "/")
            claves = [o["Key"][len(self.prefijo):] for p in paginas for o in p.get("Contents", [])]
        return sorted(c for c in claves if not c.endswith("/") and _es_de_prueba(c))

    def subir(self, origen, clave):
        """Devuelve la clave con la que quedó guardado."""
        if self._donde(clave)["Bucket"] == self.bucket_entrada and clave.lower().endswith(".mp4"):
            clave = clave[:-len(".mp4")] + ".mov"
        tipo = mimetypes.guess_type(clave)[0] or "application/octet-stream"
        donde = self._donde(clave)
        with _errores_de_aws():
            self.s3.upload_file(str(origen), donde["Bucket"], donde["Key"], ExtraArgs={"ContentType": tipo})
            if self.cola and donde["Bucket"] == self.bucket_entrada:
                cliente_sqs().send_message(QueueUrl=self.cola, MessageBody=json.dumps({"Records": [{"s3": {
                    "bucket": {"name": donde["Bucket"]}, "object": {"key": quote_plus(donde["Key"])}}}]}))
        return clave

    def descargar(self, clave, destino):
        donde = self._donde(clave)
        with _errores_de_aws():
            self.s3.download_file(donde["Bucket"], donde["Key"], str(destino))

    def ruta(self, clave):
        """Un enlace temporal para que el navegador lea el archivo directo de S3, o None si no está."""
        with _errores_de_aws():
            try:
                self.s3.head_object(**self._donde(clave))
            except ClientError as e:
                if e.response["Error"]["Code"] == "404":
                    return None
                raise
            return self.s3.generate_presigned_url("get_object", Params=self._donde(clave),
                                                  ExpiresIn=ENLACE_VALIDO_S)

    def leer_bytes(self, clave):
        with _errores_de_aws():
            try:
                return self.s3.get_object(**self._donde(clave))["Body"].read()
            except self.s3.exceptions.NoSuchKey:
                return None

    def leer_json(self, clave):
        datos = self.leer_bytes(clave)
        return None if datos is None else json.loads(datos)

    def escribir_json(self, clave, datos):
        texto = json.dumps(datos, ensure_ascii=False, allow_nan=False)
        with _errores_de_aws():
            self.s3.put_object(**self._donde(clave), Body=texto.encode(), ContentType="application/json")

    def borrar(self, clave):
        with _errores_de_aws():
            self.s3.delete_object(**self._donde(clave))


def crear_almacen_s3():
    faltan = [v for v in ("BUCKET_ENTRADA", "BUCKET_SALIDA") if not os.environ.get(v)]
    if faltan:
        raise ValueError(f"Faltan variables: {', '.join(faltan)}")
    return AlmacenS3(os.environ["BUCKET_ENTRADA"], os.environ["BUCKET_SALIDA"],
                     os.environ.get("PREFIJO", "demo-facultad/"), cola=os.environ.get("COLA_DEMO_URL"))


def claves_del_mensaje(cuerpo, almacen):
    """Las claves propias de un aviso de S3. Las de otros buckets, fuera del prefijo o sin la marca de prueba
    no se devuelven."""
    claves = []
    for registro in json.loads(cuerpo).get("Records", []):
        bucket = registro["s3"]["bucket"]["name"]
        clave = unquote_plus(registro["s3"]["object"]["key"])  # S3 la manda codificada como URL
        propia = clave[len(almacen.prefijo):]
        if bucket == almacen.bucket_entrada and clave.startswith(almacen.prefijo) and _es_de_prueba(propia):
            claves.append(propia)
    return claves


def recibir_y_atender(sqs, url_cola, almacen, atender, espera=ESPERA_SQS_S):
    """Toma un mensaje y lo borra solo si todo salió bien. Si no, SQS lo vuelve a entregar y, según la
    configuración de la cola, termina en la cola de errores. Un mensaje ajeno nunca se borra."""
    with _errores_de_aws():
        respuesta = sqs.receive_message(QueueUrl=url_cola, MaxNumberOfMessages=1, WaitTimeSeconds=espera,
                                        VisibilityTimeout=VISIBILIDAD_S)
    for mensaje in respuesta.get("Messages", []):
        try:
            prueba = json.loads(mensaje["Body"]).get("Event") == "s3:TestEvent"
            claves = [] if prueba else claves_del_mensaje(mensaje["Body"], almacen)
        except (ValueError, KeyError, TypeError, AttributeError):
            log.warning("Mensaje con un formato desconocido: no se borra")
            continue
        if not claves and not prueba:
            log.warning("Mensaje que no es de %s: no se borra. ¿Es la cola correcta?", almacen.prefijo)
            continue
        resultados = [atender(almacen, clave) for clave in claves]
        if all(resultados):
            with _errores_de_aws():
                sqs.delete_message(QueueUrl=url_cola, ReceiptHandle=mensaje["ReceiptHandle"])


def cliente_sqs():
    return boto3.client("sqs")
