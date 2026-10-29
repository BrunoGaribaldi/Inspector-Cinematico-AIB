import numpy as np
import pandas as pd

from src import config


def ic_por_pozo(acierto, pozo, repeticiones=2000, nivel=0.95, semilla=config.SEMILLA):
    """Intervalo de confianza de una tasa remuestreando pozos, no fotos.

    Las fotos de un mismo pozo no son independientes: remuestrearlas una por una daria
    un intervalo mas angosto de lo que corresponde.
    """
    por_pozo = pd.DataFrame({"aciertos": acierto.astype(float), "pozo": pozo}).groupby("pozo")["aciertos"].agg(["sum", "size"])
    rng = np.random.default_rng(semilla)
    idx = rng.integers(0, len(por_pozo), size=(repeticiones, len(por_pozo)))
    tasas = por_pozo["sum"].to_numpy()[idx].sum(axis=1) / por_pozo["size"].to_numpy()[idx].sum(axis=1)
    alfa = (1 - nivel) / 2
    return np.quantile(tasas, [alfa, 1 - alfa])


def tasa_por_grupo(df, acierto, grupo):
    """Tasa por grupo con cantidad de fotos, de pozos e intervalo por pozo."""
    filas = []
    for valor, g in df.groupby(grupo):
        lo, hi = ic_por_pozo(g[acierto], g["pozo"])
        filas.append({grupo: valor, "fotos": len(g), "pozos": g["pozo"].nunique(),
                      "tasa": g[acierto].mean(), "ic_inf": lo, "ic_sup": hi})
    return pd.DataFrame(filas).set_index(grupo)
