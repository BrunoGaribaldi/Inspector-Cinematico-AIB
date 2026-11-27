import numpy as np
import pandas as pd
import pytest

from src.notebooks import config, entrenamiento, modelo_nuevo


@pytest.fixture(scope="module")
def fotos():
    return modelo_nuevo.fotos()


@pytest.mark.parametrize("mvp, nuevo", [(config.MANIFIESTO, config.MANIFIESTO_V2), (config.CAJAS, config.CAJAS_V2)])
def test_los_archivos_nuevos_son_los_del_mvp_con_filas_agregadas_al_final(mvp, nuevo):
    viejo, actual = mvp.read_bytes(), nuevo.read_bytes()
    assert actual[:len(viejo)] == viejo and len(actual) > len(viejo)


def test_el_manifiesto_nuevo_tiene_las_filas_esperadas():
    assert len(pd.read_csv(config.MANIFIESTO_V2, usecols=["imagen"])) == config.MANIFIESTO_V2_FILAS


def test_un_pozo_fisico_queda_entero_en_un_conjunto_y_los_fijos_van_a_train():
    s = pd.read_csv(config.SPLIT_V2)
    assert set(s["conjunto"]) == {"train", "val"}
    assert (s.groupby("pozo_fisico")["conjunto"].nunique() == 1).all()
    assert (s.set_index("pozo").loc[sorted(modelo_nuevo.FIJOS_TRAIN), "conjunto"] == "train").all()
    assert s.set_index("pozo").loc[["A02", "A11", "CAm-250"], "pozo_fisico"].nunique() == 1


def test_las_fotos_del_modelo_nuevo_no_tienen_fuga(fotos):
    assert len(fotos) == 5042 and fotos["conjunto"].value_counts().to_dict() == {"train": 4092, "val": 950}
    assert modelo_nuevo.fuga(fotos) == {"pozo_fisico": 0, "pozo": 0, "video_id": 0, "toma_id": 0}
    assert fotos["toma_id"].notna().all() and fotos["imagen"].is_unique


def test_cam24_entra_con_20_fotos_por_toma(fotos):
    c = fotos[fotos["pozo"] == "CAm-24"]
    assert c["toma_id"].nunique() == 22 and (c.groupby("toma_id").size() == 20).all()


def test_la_submuestra_se_queda_con_una_si_y_una_no():
    a = pd.DataFrame({"pozo": ["CAm-24"] * 40 + ["A01"] * 5, "toma_id": ["t"] * 40 + ["u"] * 5,
                      "fase": list(range(40)) + list(range(5))})
    b = modelo_nuevo.submuestra_cam24(a)
    assert sorted(b[b["pozo"] == "CAm-24"]["fase"]) == list(range(0, 40, 2))
    assert (b["pozo"] == "A01").sum() == 5


def test_el_puntaje_es_cero_si_train_y_val_son_iguales_y_val_tiene_el_tamano_buscado():
    m = {"x": pd.DataFrame({"a": [10, 10], "b": [5, 5]})}
    s, fraccion = modelo_nuevo.puntaje(np.array([True, False]), m, pd.Series([15, 15]), objetivo=0.5)
    assert s == pytest.approx(0) and fraccion == pytest.approx(0.5)


def test_la_busqueda_del_split_es_reproducible():
    a = pd.DataFrame({"pozo_fisico": [f"p{i}" for i in range(12)] * 3,
                      **{at: np.random.default_rng(0).choice(["u", "v"], 36) for at in modelo_nuevo.ATRIBUTOS}})
    r1, s1 = modelo_nuevo.buscar_split(a, fijos_train={"p0"}, iteraciones=300, min_grupos=2, requeridas=None)
    r2, s2 = modelo_nuevo.buscar_split(a, fijos_train={"p0"}, iteraciones=300, min_grupos=2, requeridas=None)
    assert r1.equals(r2) and s1 == s2 and r1["p0"] == "train"


def test_el_dataset_del_modelo_nuevo_tiene_train_y_val_y_las_fotos_sin_yugo_van_vacias(tmp_path):
    yaml = entrenamiento.armar_dataset(tmp_path, modelo_nuevo=True)
    assert not any(linea.startswith("test:") for linea in yaml.read_text().splitlines())
    etiquetas = {c: list((tmp_path / "labels" / c).glob("*.txt")) for c in ("train", "val")}
    assert {c: len(v) for c, v in etiquetas.items()} == {"train": 4092, "val": 950}
    assert sum(e.read_text() == "" for v in etiquetas.values() for e in v) == 2
