"""Espera videos nuevos, los procesa y deja el resultado.

    python -m servicios.worker
"""
import logging
import os
import tempfile
import time
from functools import partial
from pathlib import Path

from servicios.almacen import crear_almacen, id_de_entrada
from servicios.correo import avisar, redactar
from src.hibrido.parametros import UMBRAL_SEMILLA
from src.pipeline import cargar_modelo, procesar

ESPERA_S = 2
ESPERA_S3_S = 10  # revisar S3 tiene costo y demora
log = logging.getLogger("worker")


def atender(almacen, clave, procesar=procesar, umbral=UMBRAL_SEMILLA, avisar=avisar):
    """Procesa un video. Devuelve False si falló, para que se pueda reintentar.
    Avisa por correo si falla o si el video no sirve."""
    id_ = id_de_entrada(clave)
    if id_ is None:
        log.warning("Se ignora %s: no es un video de entrada", clave)
        return True
    salida = f"salida/{id_}"
    if almacen.leer_bytes(f"{salida}/resultado.json") is not None:
        log.info("%s ya estaba procesado", id_)
        return True

    informado = 0.0

    def progreso(avance):
        nonlocal informado
        if avance - informado >= 0.05:
            informado = avance
            almacen.escribir_json(f"{salida}/estado.json", {"progreso": round(avance, 2)})

    log.info("Procesando %s", id_)
    inicio = time.monotonic()
    try:
        almacen.borrar(f"{salida}/error.json")
        almacen.escribir_json(f"{salida}/estado.json", {"progreso": 0})
        with tempfile.TemporaryDirectory() as temporal:
            video = Path(temporal) / Path(clave).name
            almacen.descargar(clave, video)
            fotos = Path(temporal) / "salida"
            resultado = procesar(video, fotos, umbral=umbral, progreso=progreso)
            for nombre in (*resultado["imagenes"].values(), resultado.get("video"), resultado.get("tabla")):
                if nombre:
                    almacen.subir(fotos / nombre, f"{salida}/{nombre}")
        # Va último: su presencia marca la inspección como lista
        almacen.escribir_json(f"{salida}/resultado.json", resultado)
    except Exception as e:
        log.exception("Falló %s", id_)
        mensaje = str(e) if isinstance(e, ValueError) else "Error interno al procesar el video"
        almacen.escribir_json(f"{salida}/error.json", {"error": mensaje})
        avisar(*redactar(id_, [mensaje]))
        return False
    log.info("%s listo en %.0f s: SPM %s", id_, time.monotonic() - inicio, resultado["spm"])
    if resultado.get("veredicto") == "no_sirve":
        avisar(*redactar(id_, resultado["avisos"], resultado))
    return True


def pendientes(almacen):
    """Videos sin resultado ni error."""
    terminados = {Path(c).parent.name for c in almacen.listar("salida")
                  if Path(c).name in ("resultado.json", "error.json")}
    return [c for c in almacen.listar("entrada") if id_de_entrada(c) not in terminados | {None}]


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    almacen = crear_almacen()
    umbral = float(os.environ.get("UMBRAL", UMBRAL_SEMILLA))
    cargar_modelo()
    # Variable propia a propósito: leer una cola que usa otro sistema le quita sus mensajes
    cola = os.environ.get("COLA_DEMO_URL")
    if cola:
        from servicios.aws import cliente_sqs, recibir_y_atender
        sqs = cliente_sqs()
    espera = ESPERA_S3_S if os.environ.get("MODO") == "s3" else ESPERA_S
    log.info("Esperando videos por %s (umbral %s)", "SQS" if cola else "revisión de la entrada", umbral)
    while True:
        try:
            if cola:
                recibir_y_atender(sqs, cola, almacen, partial(atender, umbral=umbral))
            else:
                for clave in pendientes(almacen):
                    atender(almacen, clave, umbral=umbral)
                time.sleep(espera)
        except OSError as e:  # un corte de red no tiene que terminar el worker
            log.error("Falló el almacenamiento o la cola: %s", e)
            time.sleep(ESPERA_S3_S)


if __name__ == "__main__":
    main()
