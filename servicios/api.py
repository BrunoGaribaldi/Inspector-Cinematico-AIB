"""API de las inspecciones: recibe videos y muestra lo que dejó el worker. No usa la GPU.

    uvicorn servicios.api:app --port 8000
"""
import logging
import tempfile
from pathlib import Path
from typing import Literal

import cv2
from fastapi import Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

from servicios.almacen import EXTENSIONES, ID_VALIDO, crear_almacen, id_de_entrada, nueva_clave_entrada

MAXIMO_BYTES = 1024 ** 3
MARGEN_FORMULARIO = 1024 ** 2
log = logging.getLogger("api")

app = FastAPI(title="Inspecciones de AIB")


def almacen():
    return crear_almacen()


def _muy_grande():
    return JSONResponse({"detail": "El video supera el tamaño máximo"}, status_code=413)


@app.middleware("http")
async def limitar_tamano(request: Request, siguiente):
    # Antes de que el archivo se reciba entero y ocupe disco
    largo = request.headers.get("content-length", "0")
    if largo.isdigit() and int(largo) > MAXIMO_BYTES + MARGEN_FORMULARIO:
        return _muy_grande()
    return await siguiente(request)


@app.exception_handler(OSError)
def almacenamiento_no_disponible(request: Request, error: OSError):
    log.error("Falló el almacenamiento: %s", error)
    return JSONResponse({"detail": "El almacenamiento no está disponible"}, status_code=503)


def _estado(datos, id_):
    salida = f"salida/{id_}"
    resultado = datos.leer_json(f"{salida}/resultado.json")
    if resultado is not None:
        return {"id": id_, "estado": "listo", "progreso": 1, "resultado": resultado, "error": None}
    fallo = datos.leer_json(f"{salida}/error.json")
    if fallo is not None:
        return {"id": id_, "estado": "error", "progreso": 0, "resultado": None, "error": fallo["error"]}
    avance = datos.leer_json(f"{salida}/estado.json")
    return {"id": id_, "estado": "procesando" if avance else "en_cola",
            "progreso": avance["progreso"] if avance else 0, "resultado": None, "error": None}


def _ids(datos):
    return {id_de_entrada(c) for c in datos.listar("entrada")} - {None}


def _existente(datos, id_):
    if not ID_VALIDO.fullmatch(id_) or id_ not in _ids(datos):
        raise HTTPException(404, "No existe esa inspección")
    return id_


@app.get("/api/salud")
def salud():
    return {"estado": "ok"}


@app.get("/api/inspecciones")
def listar(datos=Depends(almacen)):
    lista = []
    for id_ in sorted(_ids(datos), reverse=True):
        e = _estado(datos, id_)
        r = e.pop("resultado") or {}
        lista.append({**e, **{c: r.get(c) for c in ("spm", "carrera_px", "veredicto")}})
    return lista


@app.get("/api/inspecciones/{id_}")
def detalle(id_: str, datos=Depends(almacen)):
    return _estado(datos, _existente(datos, id_))


@app.get("/api/inspecciones/{id_}/imagenes/{cual}")
def imagen(id_: str, cual: Literal["pms", "pmi"], datos=Depends(almacen)):
    contenido = datos.leer_bytes(f"salida/{_existente(datos, id_)}/{cual}.jpg")
    if contenido is None:
        raise HTTPException(404, "Esa imagen no está disponible")
    return Response(contenido, media_type="image/jpeg")


@app.get("/api/inspecciones/{id_}/video")
def video_anotado(id_: str, datos=Depends(almacen)):
    archivo = datos.ruta(f"salida/{_existente(datos, id_)}/video.mp4")
    if archivo is None:
        raise HTTPException(404, "Ese video no está disponible")
    if isinstance(archivo, str):  # con S3 es un enlace temporal
        return RedirectResponse(archivo)
    # FileResponse atiende pedidos parciales, que el navegador usa para adelantar
    return FileResponse(archivo, media_type="video/mp4")


@app.post("/api/inspecciones", status_code=202)
def cargar(archivo: UploadFile, datos=Depends(almacen)):
    extension = Path(archivo.filename or "").suffix.lower()
    if extension not in EXTENSIONES:
        raise HTTPException(400, f"El archivo tiene que ser un video ({', '.join(sorted(EXTENSIONES))})")
    with tempfile.TemporaryDirectory() as temporal:
        video = Path(temporal) / f"video{extension}"
        recibido = 0
        with video.open("wb") as destino:
            while parte := archivo.file.read(1024 ** 2):
                recibido += len(parte)
                if recibido > MAXIMO_BYTES:
                    return _muy_grande()
                destino.write(parte)
        cap = cv2.VideoCapture(str(video))
        legible = cap.isOpened() and cap.read()[0]
        cap.release()
        if not legible:
            raise HTTPException(400, "No se puede leer el video")
        clave = nueva_clave_entrada(extension)
        datos.subir(video, clave)
    return {"id": id_de_entrada(clave)}
