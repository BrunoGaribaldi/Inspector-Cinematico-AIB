"""De la posición vertical del yugo en el tiempo a SPM, carrera, velocidad y aceleración."""
import numpy as np
from scipy.signal import find_peaks, savgol_filter

SEPARACION_MINIMA_S = 3.2  # entre extremos del mismo tipo: admite hasta unos 18 SPM
PROMINENCIA = 0.3  # fracción de la amplitud
VENTANA_SUAVIZADO_S = 1.0
AMPLITUD_MINIMA = 0.5  # en alturas de caja; por debajo el equipo se considera detenido
DETECCION_MINIMA_PCT = 50
HUECO_LARGO_S = 0.5  # sin detección por más tiempo: ahí no se miden extremos
HUECO_QUE_TAPA_UN_EXTREMO_S = SEPARACION_MINIMA_S / 2  # puede ocultar un extremo entero
MARGEN_HUECO_S = 0.25
CAMBIO_ZOOM = 0.3  # fracción de la altura de caja
MOVIMIENTO_CAMARA = 0.05  # vertical, como fracción de la carrera
HISTERESIS = 0.1  # fracción de la amplitud a cada lado de la mitad del recorrido
COBERTURA_FINA = 0.8  # parte de los cuadros con detección que tiene que tener la posición fina para usarla


def _rango(v):
    return float(np.percentile(v, 95) - np.percentile(v, 5))


def _mas_tipico(indices, y):
    """El extremo más cercano a la mediana, para mostrar su cuadro."""
    return indices[np.argmin(np.abs(y[indices] - np.median(y[indices])))]


def _junto_a_hueco(t, hay):
    """Marca las muestras que caen en un hueco largo o pegadas a él: ahí la posición es inventada."""
    marca = np.zeros(len(t), bool)
    vistos = t[hay]
    paso = np.median(np.diff(t)) if len(t) > 1 else 0
    for desde, hasta in zip(vistos[:-1], vistos[1:]):
        if hasta - desde - paso > HUECO_LARGO_S:
            marca |= (t >= desde - MARGEN_HUECO_S) & (t <= hasta + MARGEN_HUECO_S)
    return marca


def _veredicto(resultado, avisos):
    if resultado["spm"] is None or resultado["carrera_px"] is None:
        return "no_sirve"
    return "revisar" if avisos else "apto"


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


def _series(t, y, pmi):
    """Tiempo, posición, velocidad y aceleración, con arriba positivo y el cero en los PMI o, si no se vieron, en el
    punto más bajo. La velocidad y la aceleración son las derivadas del mismo polinomio que suaviza la posición.
    Restando cuadros vecinos, en cambio, vuelve a aparecer el temblor que el suavizado sacó. Las curvas empiezan media
    ventana después y terminan media ventana antes, porque en las puntas no hay datos de los dos lados y la aceleración
    se dispara."""
    paso = np.median(np.diff(t)) if len(t) > 1 else 1.0
    ventana = max(5, int(VENTANA_SUAVIZADO_S / paso) | 1)
    if len(y) > ventana:
        suave, velocidad, aceleracion = (savgol_filter(y, ventana, 3, deriv=d, delta=paso) for d in range(3))
    else:
        suave, velocidad, aceleracion = y, np.zeros_like(y), np.zeros_like(y)
    cero = np.median(suave[pmi]) if len(pmi) else suave.max()
    borde = ventana // 2 if len(y) > 2 * ventana else 0
    return tuple(v[borde:len(y) - borde] for v in (t, cero - suave, -velocidad, -aceleracion))


def calcular_metricas(t, y, alto, camara_y, y_fina=None):
    """Un valor por cuadro procesado; NaN en y, alto donde no hubo detección.

    y es la coordenada de imagen (crece hacia abajo): el punto muerto superior (PMS)
    es el mínimo de y, y el inferior (PMI) el máximo. camara_y es cuánto se desplazó
    en vertical el fondo desde el primer cuadro. y_fina es la posición afinada y sin el movimiento de la cámara
    (posicion.py): con ella se calculan las series, y si falta se usa y. SPM, carrera, avisos y veredicto salen
    siempre de y.

    El veredicto es "no_sirve" si no se pudo medir SPM o carrera, "revisar" si se midió
    pero hay algún aviso, y "apto" si no hay ninguno.
    """
    t, y, alto, camara_y = (np.asarray(v, dtype=float) for v in (t, y, alto, camara_y))
    hay = ~np.isnan(y)
    resultado = {"spm": None, "carrera_px": None, "pms_px": None, "pmi_px": None,
                 "t_pms": None, "t_pmi": None}
    if not hay.any():
        return {**resultado, "cuadros_detectados_pct": 0.0, "veredicto": "no_sirve",
                "avisos": ["No se detectó el yugo en ningún cuadro: el modelo no lo reconoce en este video"],
                "series": {nombre: [] for nombre in ("t", "posicion", "velocidad", "aceleracion")}}

    avisos = []
    detectado = 100 * hay.mean()
    if detectado < DETECCION_MINIMA_PCT:
        avisos.append(f"El yugo se detectó solo en el {detectado:.0f} % de los cuadros")

    alto_tipico = float(np.median(alto[hay]))
    if _rango(alto[hay]) > CAMBIO_ZOOM * alto_tipico:
        avisos.append("El zoom o la distancia parecen haber cambiado: la carrera no es confiable")

    paso = np.median(np.diff(t)) if len(t) > 1 else 0
    # Tiempo sin detección entre dos vistas seguidas, contando el principio y el final del video
    huecos = np.diff(t[hay], prepend=t[0] - paso, append=t[-1] + paso) - paso
    largos = huecos[huecos > HUECO_LARGO_S]
    if len(largos):
        avisos.append(f"Hay tramos de más de {HUECO_LARGO_S} s sin detectar el yugo "
                      f"({len(largos)}, el mayor de {largos.max():.1f} s)".replace(".", ","))

    # Solo entre la primera y la última detección: no se extrapola
    primero, ultimo = np.flatnonzero(hay)[[0, -1]]
    tramo = slice(primero, ultimo + 1)
    t_tramo = t[tramo]
    y_tramo = np.interp(t_tramo, t[hay], y[hay])

    indices_pmi = []
    fps = 1 / np.median(np.diff(t))
    ventana = max(5, int(VENTANA_SUAVIZADO_S * fps) | 1)
    if len(y_tramo) > ventana:
        # El híbrido no deja cajas sueltas que haya que filtrar: alcanza con suavizar el temblor de la medición
        y_tramo = savgol_filter(y_tramo, ventana, 3)
        amplitud = _rango(y_tramo)
        if amplitud < AMPLITUD_MINIMA * alto_tipico:
            avisos.append("No se ve movimiento del yugo: el equipo parece detenido")
        else:
            opciones = {"distance": max(1, int(SEPARACION_MINIMA_S * fps)),
                        "prominence": PROMINENCIA * amplitud}
            pmi, _ = find_peaks(y_tramo, **opciones)
            pms, _ = find_peaks(-y_tramo, **opciones)
            marca = _junto_a_hueco(t_tramo, hay[tramo])
            tapado = (np.diff(t[hay]) - paso > HUECO_QUE_TAPA_UN_EXTREMO_S).any()
            # Un período vale solo si sus dos extremos se vieron y no pudo perderse otro en el medio
            periodos = []
            for extremos in (pmi, pms):
                for a, b in zip(extremos[:-1], extremos[1:]):
                    visto = t[hay][(t[hay] >= t_tramo[a]) & (t[hay] <= t_tramo[b])]
                    if not (marca[a] or marca[b]
                            or (np.diff(visto) - paso > HUECO_QUE_TAPA_UN_EXTREMO_S).any()):
                        periodos.append(t_tramo[b] - t_tramo[a])
            un_solo_ciclo = len(pmi) < 2 and len(pms) < 2
            pmi, pms = pmi[~marca[pmi]], pms[~marca[pms]]
            if len(pmi) and len(pms):
                indices_pmi = pmi
                pmi_px, pms_px = float(np.median(y_tramo[pmi])), float(np.median(y_tramo[pms]))
                resultado.update(
                    carrera_px=pmi_px - pms_px, pms_px=pms_px, pmi_px=pmi_px,
                    t_pms=float(t_tramo[_mas_tipico(pms, y_tramo)]),
                    t_pmi=float(t_tramo[_mas_tipico(pmi, y_tramo)]))
                if un_solo_ciclo and not tapado:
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
        avisos.append("No quedan ciclos completos sin huecos para medir" if len(largos) else
                      "No hay ciclos suficientes para medir: grabar un video más largo")

    # Las series salen de la posición fina si alcanza, y si no de la misma posición que el resto
    y_serie = np.interp(t_tramo, t[hay], y[hay])
    if y_fina is not None:
        fina = np.asarray(y_fina, dtype=float)
        con_fina = np.isfinite(fina)
        if con_fina[hay].mean() >= COBERTURA_FINA:
            y_serie = np.interp(t_tramo, t[con_fina], fina[con_fina])
    t_serie, posicion, velocidad, aceleracion = _series(t_tramo, y_serie, indices_pmi)

    return {**resultado, "cuadros_detectados_pct": float(detectado), "avisos": avisos,
            "veredicto": _veredicto(resultado, avisos),
            "series": {nombre: np.round(v, 3).tolist() for nombre, v in
                       (("t", t_serie), ("posicion", posicion),
                        ("velocidad", velocidad), ("aceleracion", aceleracion))}}
