import numpy as np
import pandas as pd

from src.notebooks import config

CONJUNTOS = ["train", "val", "test"]
PROPORCIONES = {"train": 0.6, "val": 0.2, "test": 0.2}
ESTRATOS = ["tipo_yugo", "pintura"]
# Variantes que el reparto por estratos no cubre (paso 6 de 02_eda):
# los lazos negros estan en dos pozos, uno se entrena y el otro mide un pozo nuevo con la misma variante;
# el amarillo y la vista desde arriba estan en un solo pozo, que mide como anda el modelo con algo que no vio.
FIJOS = {"E02": "test", "E06": "train", "E05": "test"}
A_REPARTIR = ["yacimiento", "franja", "condicion_cielo", "resolucion", "contraluz_toma", "vista"]
CANDIDATOS = 20000


def cuotas(pozos):
    """Cuantos pozos de cada estrato van a cada conjunto (restos mayores).

    Cada estrato se reparte segun PROPORCIONES; como los pozos no se parten, primero se da la
    parte entera y los que sobran van a los pares (estrato, conjunto) de mayor resto, sin pasarse
    del tamano del estrato ni del total de cada conjunto.
    """
    tam = pozos.groupby(ESTRATOS).size()
    # el total de cada conjunto tambien sale por restos mayores, para que sumen la cantidad de pozos.
    # En un empate gana test: ahi va la medicion final y ahi caen los pozos fijos de variantes
    total = {c: int(len(pozos) * p) for c, p in PROPORCIONES.items()}
    empate = {"test": 0, "val": 1, "train": 2}
    orden = sorted(CONJUNTOS, key=lambda c: (-round(len(pozos) * PROPORCIONES[c] % 1, 9), empate[c]))
    for c in orden[:len(pozos) - sum(total.values())]:
        total[c] += 1
    ideal = pd.DataFrame({c: tam * p for c, p in PROPORCIONES.items()})
    cuota = np.floor(ideal).astype(int)

    for pozo, conjunto in FIJOS.items():
        estrato = tuple(pozos.loc[pozo, ESTRATOS])
        if cuota.loc[estrato, conjunto] == 0:
            cuota.loc[estrato, conjunto] = 1
            ideal.loc[estrato, conjunto] = 1

    # se recorre de nuevo mientras quede algun pozo sin lugar, porque un conjunto lleno puede dejar un estrato a medias
    restos = (ideal - cuota).stack().sort_values(ascending=False, kind="stable")
    cambio = True
    while cambio and (cuota.sum(axis=1) < tam).any():
        cambio = False
        for (*estrato, conjunto), _ in restos.items():
            estrato = tuple(estrato)
            falta_estrato = tam[estrato] - cuota.loc[estrato].sum()
            falta_conjunto = total[conjunto] - cuota[conjunto].sum()
            if falta_estrato > 0 and falta_conjunto > 0:
                cuota.loc[estrato, conjunto] += 1
                cambio = True
    assert (cuota.sum(axis=1) == tam).all() and all(cuota[c].sum() == total[c] for c in CONJUNTOS)
    return cuota


def _sorteo(pozos, cuota, rng):
    asignacion = dict(FIJOS)
    for estrato, g in pozos.groupby(ESTRATOS):
        libres = [p for p in g.index if p not in FIJOS]
        rng.shuffle(libres)
        restante = cuota.loc[estrato].copy()
        for p in g.index.intersection(list(FIJOS)):
            restante[FIJOS[p]] -= 1
        for conjunto in CONJUNTOS:
            n = int(restante[conjunto])
            asignacion.update(dict.fromkeys(libres[:n], conjunto))
            libres = libres[n:]
    return asignacion


def _tablas(a):
    """Fotos de cada pozo en cada valor de las variables a repartir, para no recontar en cada sorteo."""
    tablas = {v: pd.crosstab(a["pozo"], a[v]) for v in A_REPARTIR}
    fotos = a.groupby("pozo").size().reindex(tablas[A_REPARTIR[0]].index)
    return tablas, fotos.index, fotos.to_numpy()


def _puntajes(tablas, indice, fotos, asignacion):
    conj = np.array([asignacion[p] for p in indice])
    mascaras = {c: conj == c for c in CONJUNTOS}
    puntaje = {"fotos": sum(abs(fotos[m].sum() / fotos.sum() - PROPORCIONES[c]) for c, m in mascaras.items())}
    for variable, t in tablas.items():
        t = t.to_numpy()
        total = t.sum(axis=0) / t.sum()
        puntaje[variable] = sum(np.abs(t[m].sum(axis=0) / t[m].sum() - total).sum() for m in mascaras.values())
    return puntaje


def desbalance(a, asignacion):
    """Cuanto se aleja cada conjunto del dataset completo en cada variable (0 es perfecto). Todas pesan igual."""
    tablas, indice, fotos = _tablas(a)
    return pd.Series(_puntajes(tablas, indice, fotos, dict(asignacion)), name="desbalance")


def generar(a, pozos, candidatos=CANDIDATOS, semilla=config.SEMILLA):
    """Entre `candidatos` sorteos que respetan las cuotas, devuelve el de menor desbalance y todos los puntajes."""
    cuota = cuotas(pozos)
    tablas, indice, fotos = _tablas(a)
    rng = np.random.default_rng(semilla)
    mejor, mejor_puntaje, puntajes = None, np.inf, []
    for _ in range(candidatos):
        asignacion = _sorteo(pozos, cuota, rng)
        puntaje = sum(_puntajes(tablas, indice, fotos, asignacion).values())
        puntajes.append(puntaje)
        if puntaje < mejor_puntaje:
            mejor, mejor_puntaje = asignacion, puntaje
    return pd.Series(mejor, dtype=object).sort_index().rename("conjunto"), np.array(puntajes)


def fuga(a, asignacion):
    """Cuantas unidades de cada nivel aparecen en mas de un conjunto. Tiene que dar todo cero."""
    conj = a["pozo"].map(asignacion)
    return pd.Series({nivel: int((conj.groupby(a[nivel]).nunique() > 1).sum())
                      for nivel in ["pozo", "video_id", "toma_id"]})
