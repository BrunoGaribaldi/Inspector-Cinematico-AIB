"""Hace de FlightHub 2: deja un video ya grabado en la entrada, como si llegara del dron.

    python -m scripts.simular_flighthub video.mp4
"""
import argparse
from pathlib import Path

from servicios.almacen import EXTENSIONES, crear_almacen, nueva_clave_entrada


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m scripts.simular_flighthub",
                                     description="Sube un video como si llegara del dron.")
    parser.add_argument("video", type=Path)
    args = parser.parse_args(argv)
    if not args.video.is_file():
        parser.error(f"no existe el video {args.video}")
    if args.video.suffix.lower() not in EXTENSIONES:
        parser.error(f"{args.video} no es un video ({', '.join(sorted(EXTENSIONES))})")
    clave = nueva_clave_entrada(args.video.suffix)
    clave = crear_almacen().subir(args.video, clave)
    print(f"Subido como {clave}")


if __name__ == "__main__":
    main()
