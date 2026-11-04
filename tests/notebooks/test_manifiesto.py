import pandas as pd

from src.notebooks import config


def test_manifiesto_tiene_la_forma_esperada():
    d = pd.read_csv(config.MANIFIESTO)
    assert d.shape == (config.MANIFIESTO_FILAS, config.MANIFIESTO_COLUMNAS)
    assert d.imagen.is_unique
