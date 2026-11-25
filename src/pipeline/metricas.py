"""De la posición vertical del yugo en el tiempo a SPM, carrera, velocidad y aceleración."""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, savgol_filter

SEPARACION_MINIMA_S = 3.2  # entre extremos del mismo tipo: admite hasta unos 18 SPM
PROMINENCIA = 0.3  # fracción de la amplitud
VENTANA_SUAVIZADO_S = 1.0
AMPLITUD_MINIMA = 0.5  # en alturas de caja; por debajo el equipo se considera detenido
DETECCION_MINIMA_PCT = 50
HUECO_MAXIMO_S = 5.0
CAMBIO_ZOOM = 0.3  # fracción de la altura de caja
MOVIMIENTO_CAMARA = 0.05  # vertical, como fracción de la carrera
HISTERESIS = 0.1  # fracción de la amplitud a cada lado de la mitad del recorrido


def _rango(v):
    return float(np.percentile(v, 95) - np.percentile(v, 5))


def _mas_tipico(indices, y):
    """El extremo más cercano a la mediana, para mostrar su cuadro."""
    return indices[np.argmin(np.abs(y[indices] - np.median(y[indices])))]


def _periodos_por_la_mitad(t, y, mitad, banda):
    """Tiempos entre dos pasadas seguidas por la mitad del recorrido en el mismo sentido."""
    pasadas = {True: [], False: []}
    lado = None
    for i, v in enumerate(y):
        if abs(v - mitad) <= banda:
            continue
        nuevo = bool(v > mitad)
        if lado is not None and nuevo != lado:
            # El último cruce antes de salir de la banda, interpolado entre dos cuadros
            j = i
            while (y[j - 1] > mitad) == nuevo:
                j -= 1
            pasadas[nuevo].append(np.interp(mitad, *zip(*sorted([(y[j - 1], t[j - 1]), (y[j], t[j])]))))
        lado = nuevo
    return np.concatenate([np.diff(pasadas[True]), np.diff(pasadas[False])])


def calcular_metricas(t, y, alto, camara_y):
    """Un valor por cuadro procesado; NaN en y, alto donde no hubo detección.

    y es la coordenada de imagen (crece hacia abajo): el punto muerto superior (PMS)
    es el mínimo de y, y el inferior (PMI) el máximo. camara_y es cuánto se desplazó
    en vertical el fondo desde el primer cuadro.
    """
    t, y, alto, camara_y = (np.asarray(v, dtype=float) for v in (t, y, alto, camara_y))
    hay = ~np.isnan(y)
    if not hay.any():
        raise ValueError("No se detectó el yugo en ningún cuadro")

    avisos = []
    detectado = 100 * hay.mean()
    if detectado < DETECCION_MINIMA_PCT:
        avisos.append(f"El yugo se detectó solo en el {detectado:.0f} % de los cuadros")

    alto_tipico = float(np.median(alto[hay]))
    if _rango(alto[hay]) > CAMBIO_ZOOM * alto_tipico:
        avisos.append("El zoom o la distancia parecen haber cambiado: la carrera no es confiable")

    if np.diff(t[hay], prepend=t[0], append=t[-1]).max() > HUECO_MAXIMO_S:
        avisos.append(f"Hay más de {HUECO_MAXIMO_S:.0f} s seguidos sin detectar el yugo")

    # Solo entre la primera y la última detección: no se extrapola
    primero, ultimo = np.flatnonzero(hay)[[0, -1]]
    tramo = slice(primero, ultimo + 1)
    t_tramo = t[tramo]
    y_tramo = np.interp(t_tramo, t[hay], y[hay])

    resultado = {"spm": None, "carrera_px": None, "pms_px": None, "pmi_px": None,
                 "t_pms": None, "t_pmi": None}

    fps = 1 / np.median(np.diff(t))
    ventana = max(5, int(VENTANA_SUAVIZADO_S * fps) | 1)
    if len(y_tramo) > ventana:
        y_tramo = savgol_filter(median_filter(y_tramo, size=5, mode="nearest"), ventana, 3)
        amplitud = _rango(y_tramo)
        if amplitud < AMPLITUD_MINIMA * alto_tipico:
            avisos.append("No se ve movimiento del yugo: el equipo parece detenido")
        else:
            opciones = {"distance": max(1, int(SEPARACION_MINIMA_S * fps)),
                        "prominence": PROMINENCIA * amplitud}
            pmi, _ = find_peaks(y_tramo, **opciones)
            pms, _ = find_peaks(-y_tramo, **opciones)
            periodos = np.concatenate([np.diff(t_tramo[pmi]), np.diff(t_tramo[pms])])
            if len(pmi) and len(pms):
                pmi_px, pms_px = float(np.median(y_tramo[pmi])), float(np.median(y_tramo[pms]))
                resultado.update(
                    carrera_px=pmi_px - pms_px, pms_px=pms_px, pmi_px=pmi_px,
                    t_pms=float(t_tramo[_mas_tipico(pms, y_tramo)]),
                    t_pmi=float(t_tramo[_mas_tipico(pmi, y_tramo)]))
                if not len(periodos):
                    periodos = _periodos_por_la_mitad(
                        t_tramo, y_tramo, (pmi_px + pms_px) / 2, HISTERESIS * (pmi_px - pms_px))
                    if len(periodos):
                        avisos.append("SPM estimado con un solo ciclo, entre dos pasadas por la mitad "
                                      "del recorrido")
                if len(periodos):
                    resultado["spm"] = float(60 / np.median(periodos))

    movimiento = float(np.ptp(camara_y))
    if resultado["carrera_px"] and movimiento > MOVIMIENTO_CAMARA * resultado["carrera_px"]:
        avisos.append(f"La cámara se movió en vertical durante el video ({movimiento:.0f} px, "
                      f"{100 * movimiento / resultado['carrera_px']:.0f} % de la carrera): "
                      "la carrera puede no ser confiable")

    if resultado["spm"] is None and not any("detenido" in a for a in avisos):
        avisos.append("No hay ciclos suficientes para medir: grabar un video más largo")

    # En las series "arriba" es positivo y el cero es el punto más bajo
    posicion = (resultado["pmi_px"] or y_tramo.max()) - y_tramo
    velocidad = np.gradient(posicion, t_tramo) if len(posicion) > 1 else np.zeros_like(posicion)
    aceleracion = np.gradient(velocidad, t_tramo) if len(posicion) > 1 else np.zeros_like(posicion)

    return {**resultado, "cuadros_detectados_pct": float(detectado), "avisos": avisos,
            "series": {nombre: np.round(v, 3).tolist() for nombre, v in
                       (("t", t_tramo), ("posicion", posicion),
                        ("velocidad", velocidad), ("aceleracion", aceleracion))}}
