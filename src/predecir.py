"""Detecta el yugo en una o más fotos con el modelo entrenado y devuelve las cajas en JSON.

    python -m src.predecir foto.jpg
    python -m src.predecir foto1.jpg foto2.jpg --salida cajas.json

Usa el modelo final, la versión 3 de 07_modelo_nuevo.ipynb (yolo26m con imgsz 1536), y su umbral de 0,77. Corre en el entorno de
entrenamiento (requirements-entrenamiento.txt), porque necesita Ultralytics. Si hay una GPU la usa, y si no, corre en
la CPU. Por cada foto devuelve sus cajas ordenadas de la más confiable a la menos, en píxeles y como fracción de la
foto. Una foto sin cajas quiere decir que no se encontró el yugo con ese umbral.
"""
import argparse
import json
import sys
from pathlib import Path

PESOS = Path(__file__).resolve().parents[1] / "models" / "corridas" / "yolo26m_1536_b6_v3" / "weights" / "best.pt"
IMGSZ = 1536
UMBRAL = 0.77
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def cajas_a_dict(imagen, ancho, alto, xyxy, confianzas):
    """El resultado de una foto: sus cajas de la más confiable a la menos, en píxeles y como fracción de la foto."""
    cajas = []
    for (x1, y1, x2, y2), conf in sorted(zip(xyxy, confianzas), key=lambda c: -c[1]):
        cajas.append({
            "confianza": round(float(conf), 4),
            "x1": round(float(x1), 1), "y1": round(float(y1), 1), "x2": round(float(x2), 1), "y2": round(float(y2), 1),
            "cx": round((x1 + x2) / 2 / ancho, 6), "cy": round((y1 + y2) / 2 / alto, 6),
            "w": round((x2 - x1) / ancho, 6), "h": round((y2 - y1) / alto, 6),
        })
    return {"imagen": str(imagen), "ancho": int(ancho), "alto": int(alto), "cajas": cajas}


def detectar(modelo, imagenes, umbral=UMBRAL, imgsz=IMGSZ, dispositivo=None):
    """Una entrada por foto. Las fotos se pasan de a una, para no cargarlas todas juntas en memoria. Si una foto no
    se puede leer, su entrada lleva el error y se sigue con las demás."""
    for imagen in imagenes:
        try:
            [r] = modelo.predict(str(imagen), imgsz=imgsz, conf=umbral, device=dispositivo, verbose=False)
        except Exception as e:  # una foto rota no tiene que cortar las demás
            yield {"imagen": str(imagen), "error": f"no se pudo leer o procesar la foto ({type(e).__name__}: {e})"}
            continue
        alto, ancho = r.orig_shape
        yield cajas_a_dict(imagen, ancho, alto, r.boxes.xyxy.tolist(), r.boxes.conf.tolist())


def leer_argumentos(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.predecir",
                                     description="Detecta el yugo en fotos de AIB y devuelve las cajas en JSON.")
    parser.add_argument("imagenes", nargs="+", type=Path, help="una o más fotos")
    parser.add_argument("--pesos", type=Path, default=PESOS, help="modelo a usar (por defecto, la versión 3 del cuaderno 7)")
    parser.add_argument("--umbral", type=float, default=UMBRAL, help="confianza mínima de una caja (por defecto 0,77)")
    parser.add_argument("--imgsz", type=int, default=IMGSZ, help="tamaño al que se achica la foto (por defecto 1536)")
    parser.add_argument("--dispositivo", help="'cpu' o el número de la GPU (por defecto, la GPU si hay)")
    parser.add_argument("--salida", type=Path, help="archivo donde guardar el JSON (por defecto, la pantalla)")
    args = parser.parse_args(argv)
    if not 0 <= args.umbral <= 1:
        parser.error("el umbral tiene que estar entre 0 y 1")
    if not args.pesos.is_file():
        parser.error(f"no existe el modelo {args.pesos}")
    for imagen in args.imagenes:
        if not imagen.is_file():
            parser.error(f"no existe la foto {imagen}")
        if imagen.suffix.lower() not in EXTENSIONES:
            parser.error(f"{imagen} no es una foto ({', '.join(sorted(EXTENSIONES))})")
    return args


def main(argv=None):
    args = leer_argumentos(argv)
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Falta Ultralytics. Este script corre en el entorno de entrenamiento (requirements-entrenamiento.txt).")
    resultados = list(detectar(YOLO(str(args.pesos)), args.imagenes, args.umbral, args.imgsz, args.dispositivo))
    texto = json.dumps(resultados, ensure_ascii=False, indent=2)
    if args.salida:
        args.salida.write_text(texto + "\n", encoding="utf-8")
    else:
        print(texto)
    if any("error" in r for r in resultados):
        sys.exit(1)


if __name__ == "__main__":
    main()
