from src import datos


def test_alcance_son_las_laterales_sin_el_pozo_de_iluminacion():
    a, _ = datos.filtrar_alcance(datos.cargar_manifiesto())
    assert len(a) == 4010
    assert a["pozo"].nunique() == 40
    assert set(a["vista"]) == datos.VISTAS_LATERALES
    assert datos.POZO_ILUMINACION not in set(a["pozo"])


def test_el_alcance_cumple_el_contrato():
    a, _ = datos.filtrar_alcance(datos.cargar_manifiesto())
    assert datos.validar(a).empty


def test_orientacion_marca_las_fotos_que_no_son_laterales():
    d = datos.cargar_manifiesto()
    a, _ = datos.filtrar_alcance(d)
    a = datos.orientacion(d, a)
    assert a["no_lateral"].sum() == 78
    assert a.loc[a["lado_invertido"], "toma_id"].nunique() == 6


def test_correccion_del_manifiesto_deja_el_contrato_limpio():
    d = datos.corregir_manifiesto(datos.cargar_manifiesto())
    assert datos.validar(d).empty


def test_limpieza_saca_las_no_laterales_y_corrige_los_lados():
    d = datos.corregir_manifiesto(datos.cargar_manifiesto())
    a, _ = datos.filtrar_alcance(d)
    a, _ = datos.limpiar_alcance(d, a)
    assert len(a) == 3932
    assert a["toma_id"].nunique() == 86
    assert not a["no_lateral"].any()
    assert not a["lado_invertido"].any()


def test_contraluz_no_queda_como_pintura():
    d = datos.corregir_manifiesto(datos.cargar_manifiesto())
    assert "contraluz (negro)" not in set(d["pintura_color"])
    assert set(d.loc[d["pozo"].isin(datos.CORRECCIONES_PINTURA), "pintura_color"]) == {"óxido"}
