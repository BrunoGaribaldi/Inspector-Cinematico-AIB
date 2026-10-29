import pandas as pd

from src import evaluacion


def test_intervalo_por_pozo_es_reproducible_y_contiene_la_tasa():
    acierto = pd.Series([1, 1, 0, 1, 0, 0, 1, 1, 1, 0] * 4)
    pozo = pd.Series([f"P{i % 8}" for i in range(40)])
    a = evaluacion.ic_por_pozo(acierto, pozo)
    b = evaluacion.ic_por_pozo(acierto, pozo)
    assert (a == b).all()
    assert a[0] <= acierto.mean() <= a[1]


def test_todos_los_pozos_iguales_da_intervalo_cerrado():
    acierto = pd.Series([1] * 30)
    pozo = pd.Series([f"P{i % 3}" for i in range(30)])
    assert list(evaluacion.ic_por_pozo(acierto, pozo)) == [1.0, 1.0]
