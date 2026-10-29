import hashlib

import pandas as pd

from src import config


def test_manifiesto_no_cambio():
    huella = hashlib.sha256(config.MANIFIESTO.read_bytes()).hexdigest()
    assert huella == config.MANIFIESTO_SHA256


def test_manifiesto_tiene_la_forma_esperada():
    d = pd.read_csv(config.MANIFIESTO)
    assert d.shape == (config.MANIFIESTO_FILAS, config.MANIFIESTO_COLUMNAS)
    assert d.imagen.is_unique
