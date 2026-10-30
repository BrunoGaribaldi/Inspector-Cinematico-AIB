import numpy as np
import pandas as pd

from src import config

CONJUNTOS = ["train", "val", "test"]
PROPORCIONES = {"train": 0.6, "val": 0.2, "test": 0.2}
ESTRATOS = ["yacimiento", "pintura"]
FIJOS = {"E02": "test"}  # asegura un pozo de Fernandez Oro en test (paso 8 del EDA)
CANDIDATOS = 1000


def cuotas(pozos):
    """Cuantos pozos de cada estrato van a cada conjunto (restos mayores).

    Cada estrato se reparte segun PROPORCIONES; como los pozos no se parten, primero se da la
    parte entera y los que sobran van a los pares (estrato, conjunto) de mayor resto, sin pasarse
    del tamano del estrato ni del total de cada conjunto.
    """
    tam = pozos.groupby(ESTRATOS).size()
    total = {c: round(len(pozos) * p) for c, p in PROPORCIONES.items()}
    ideal = pd.DataFrame({c: tam * p for c, p in PROPORCIONES.items()})
    cuota = np.floor(ideal).astype(int)

    for pozo, conjunto in FIJOS.items():
        estrato = tuple(pozos.loc[pozo, ESTRATOS])
        if cuota.loc[estrato, conjunto] == 0:
            cuota.loc[estrato, conjunto] = 1
            ideal.loc[estrato, conjunto] = 1

    restos = (ideal - cuota).stack().sort_values(ascending=False, kind="stable")
    for (*estrato, conjunto), _ in restos.items():
        estrato = tuple(estrato)
        falta_estrato = tam[estrato] - cuota.loc[estrato].sum()
        falta_conjunto = total[conjunto] - cuota[conjunto].sum()
        if falta_estrato > 0 and falta_conjunto > 0:
            cuota.loc[estrato, conjunto] += 1
    assert (cuota.sum(axis=1) == tam).all() and all(cuota[c].sum() == total[c] for c in CONJUNTOS)
    return cuota


def _sorteo(pozos, cuota, rng):
    asignacion = pd.Series(FIJOS, dtype=object)
    for estrato, g in pozos.groupby(ESTRATOS):
        libres = [p for p in g.index if p not in FIJOS]
        rng.shuffle(libres)
        restante = cuota.loc[estrato].copy()
        for p in g.index.intersection(list(FIJOS)):
            restante[FIJOS[p]] -= 1
        for conjunto in CONJUNTOS:
            n = int(restante[conjunto])
            asignacion = pd.concat([asignacion, pd.Series(conjunto, index=libres[:n])])
            libres = libres[n:]
    return asignacion


def desbalance(a, asignacion):
    """Cuanto se aleja cada conjunto del dataset completo en franja, fotos y lados (0 es perfecto)."""
    conj = a["pozo"].map(asignacion)
    franja_total = a["franja"].value_counts(normalize=True)
    izquierda_total = (a["vista"] == "laterali").mean()
    puntaje = 0.0
    for c in CONJUNTOS:
        s = a[conj == c]
        franja = s["franja"].value_counts(normalize=True).reindex(franja_total.index, fill_value=0)
        puntaje += (franja - franja_total).abs().sum()
        puntaje += 2 * abs(len(s) / len(a) - PROPORCIONES[c])
        puntaje += abs((s["vista"] == "laterali").mean() - izquierda_total)
    return puntaje


def generar(a, pozos, candidatos=CANDIDATOS, semilla=config.SEMILLA):
    """Entre `candidatos` sorteos que respetan las cuotas, devuelve el de menor desbalance."""
    cuota = cuotas(pozos)
    rng = np.random.default_rng(semilla)
    mejor, mejor_puntaje = None, np.inf
    for _ in range(candidatos):
        asignacion = _sorteo(pozos, cuota, rng)
        puntaje = desbalance(a, asignacion)
        if puntaje < mejor_puntaje:
            mejor, mejor_puntaje = asignacion, puntaje
    return mejor.sort_index().rename("conjunto"), mejor_puntaje


def fuga(a, asignacion):
    """Cuantas unidades de cada nivel aparecen en mas de un conjunto. Tiene que dar todo cero."""
    conj = a["pozo"].map(asignacion)
    return pd.Series({nivel: int((conj.groupby(a[nivel]).nunique() > 1).sum())
                      for nivel in ["pozo", "video_id", "toma_id"]})
