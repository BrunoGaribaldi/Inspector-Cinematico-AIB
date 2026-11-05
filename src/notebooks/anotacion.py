import numpy as np

ETIQUETA = "rod_head"

SEMILLAS_MINIMAS = 10
FOTOS_POR_SEMILLA = 4.5

# Vuelos de CAm-24 que se anotan, con el motivo de cada uno. Cada vuelo son dos tomas, una por lado.
VUELOS_CAM24 = {
    "lluvia medida, 0,10 mm": ("20261008_170505", "20261008_170652"),
    "lluvia medida, 0,49 mm": ("20261012_140517", "20261012_140704"),
    "lluvia medida, 2,9 a 3,3 mm": ("20261012_170734", "20261012_170923"),
    "mañana despejada": ("20261012_082039", "20261012_082227"),
    "mucho sol al mediodía": ("20261011_140503", "20261011_140651"),
    "sol bajo a la tarde": ("20261011_170517", "20261011_170705"),
    "nublado muy oscuro": ("20261015_080522", "20261015_080710"),
    "mañana siguiente a la lluvia, con el suelo mojado": ("20261013_080500", "20261013_080648"),
    "nublado con mucha radiación": ("20261010_110508", "20261010_110656"),
}


def elegir_semillas(g):
    """Fotos de una toma que se anotan a mano: repartidas parejas en la fase, con la primera y la ultima."""
    g = g.sort_values("fase")
    n = min(len(g), max(SEMILLAS_MINIMAS, round(len(g) / FOTOS_POR_SEMILLA)))
    return g.iloc[np.unique(np.round(np.linspace(0, len(g) - 1, n)).astype(int))]

