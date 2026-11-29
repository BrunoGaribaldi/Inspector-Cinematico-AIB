"""Detector híbrido del yugo en video: YOLO busca y matchTemplate sigue.

YOLO corre en 1 de cada 5 cuadros y sus detecciones confiables son semillas. Entre dos semillas el yugo se sigue
cuadro por cuadro buscando el recorte de cada una con matchTemplate, hacia adelante en el tiempo desde la anterior y
hacia atrás desde la siguiente. El video se lee dos veces: primero para YOLO y después para seguir.

    from src.hibrido import detectar
    tabla, datos = detectar("video.mp4")
"""
from src.hibrido.detectar import COLUMNAS, detectar

__all__ = ["COLUMNAS", "detectar"]
