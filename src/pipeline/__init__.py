"""Procesa un video de inspección. `procesar` es el único punto que usa el resto del sistema.

Para enchufar otro pipeline alcanza con reemplazar esta función respetando la firma y las claves del resultado.
"""
from pathlib import Path

from src.hibrido.parametros import UMBRAL_SEMILLA
from src.pipeline.deteccion import cargar_modelo, guardar_cuadro, leer_posiciones
from src.pipeline.metricas import calcular_metricas


def procesar(video: Path, salida: Path, umbral: float = UMBRAL_SEMILLA, progreso=None) -> dict:
    """Mide SPM y carrera del yugo y deja pms.jpg, pmi.jpg, video.mp4 (con las detecciones) y tabla.csv (la
    posición del yugo y de la cámara en cada cuadro) en `salida`. `posicion`, en el resultado, dice con qué se
    calcularon la velocidad y la aceleración (posicion.py).

    `umbral` es la confianza mínima de YOLO para que una detección sea semilla del híbrido.

    `progreso`, si se pasa, recibe un número de 0 a 1. Lanza ValueError si el video no se puede leer.
    Si no se detecta el yugo no es un error: el resultado lleva veredicto "no_sirve".
    Necesita ffmpeg instalado.
    """
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    p = leer_posiciones(video, cargar_modelo(), umbral, progreso=progreso, destino=salida / "video.mp4")
    p["tabla"].to_csv(salida / "tabla.csv", index=False)
    m = calcular_metricas(p["t"], p["y"], p["alto"], p["camara_y"], p["y_fina"])

    imagenes = {}
    for nombre in ("pms", "pmi"):
        instante, y = m.pop(f"t_{nombre}"), m[f"{nombre}_px"]
        imagenes[nombre] = None
        if instante is not None:
            indice = round(instante * p["fps"])
            imagenes[nombre] = f"{nombre}.jpg"
            guardar_cuadro(video, indice, y, p["cajas"].get(indice), salida / imagenes[nombre])

    return {**m, "fps": p["fps"], "duracion_s": p["duracion_s"], "imagenes": imagenes,
            "video": "video.mp4", "tabla": "tabla.csv", "posicion": p["posicion"]}
