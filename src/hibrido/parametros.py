"""Parámetros del detector híbrido.

Se eligieron con datos de desarrollo (val, CAm-24 y videos enteros de EFO-10, E05 y CAm-34) y quedan congelados: no se
ajustan mirando los pozos nuevos que se usan para evaluar. Los márgenes en píxeles se probaron en videos 4K y 1080p.
"""
PASO_YOLO = 5  # YOLO corre en 1 de cada 5 cuadros
# Elegido en val con la versión 3 (08_hibrido.ipynb, sección 5). 0,3, 0,5 y 0,77 dieron lo mismo y la regla se queda con
# el más alto, que coincide con el umbral de la versión 3 sola.
UMBRAL_SEMILLA = 0.77
CONF_MINIMA_YOLO = 0.01  # una confianza menor se anota como 0 en yolo_conf

PUNTAJE_MINIMO = 0.5  # parecido mínimo con la plantilla para aceptar una posición
TOLERANCIA_CAJAS = 0.5  # en altos de caja, entre la búsqueda hacia adelante y hacia atrás, y al enlazar semillas

MINIMO_SEMILLAS = 3  # con menos semillas no se aplican la regla de x ni el control de vecinas
VENTANA_X_S = 10  # la regla de x compara con la mediana de las semillas de los 10 s de alrededor
TOLERANCIA_X_CAJAS = 1.5  # distancia máxima a esa mediana, en anchos de caja

MARGEN_X = 40  # la búsqueda se hace en esta zona alrededor de la posición esperada, en píxeles
MARGEN_Y = 60
LADO_MINIMO = 10  # una plantilla más chica que esto, en píxeles, no se sigue

MARGEN_FRANJA = 300  # la segunda lectura guarda solo la franja vertical de las semillas, más este margen a cada lado
MAXIMO_TRAMO_S = 30  # segundos de franjas en memoria; más atrás solo queda la búsqueda hacia adelante


def como_dict():
    """Los parámetros con sus valores, para guardarlos junto con el resultado."""
    return {nombre: valor for nombre, valor in globals().items() if nombre.isupper()}
