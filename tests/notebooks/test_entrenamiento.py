from pathlib import Path

import pandas as pd
import pytest

from src.notebooks import config, datos, entrenamiento


def test_lineas_de_etiqueta_en_formato_yolo():
    cajas = pd.DataFrame({"cx": [0.5, 0.25], "cy": [0.5, 0.75], "w": [0.02, 0.01], "h": [0.04, 0.02]})
    assert entrenamiento.lineas_de_etiqueta(cajas) == ["0 0.500000 0.500000 0.020000 0.040000",
                                                       "0 0.250000 0.750000 0.010000 0.020000"]


def test_parametros_fijos_no_invierten_la_foto_y_son_reproducibles():
    assert entrenamiento.PARAMETROS["flipud"] == 0
    assert entrenamiento.PARAMETROS["seed"] == config.SEMILLA
    assert entrenamiento.PARAMETROS["deterministic"] is True


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    destino = tmp_path_factory.mktemp("yolo")
    return destino, entrenamiento.armar_dataset(destino)


def test_el_dataset_tiene_una_foto_y_una_etiqueta_por_cada_foto_del_alcance(dataset):
    destino, _ = dataset
    fotos = list((destino / "images").glob("*/*.jpg"))
    etiquetas = list((destino / "labels").glob("*/*.txt"))
    assert len(fotos) == 4352 and len(etiquetas) == 4352
    assert {f.stem for f in fotos} == {e.stem for e in etiquetas}


def test_el_dataset_respeta_el_split_sin_fuga(dataset):
    destino, _ = dataset
    conjunto = pd.read_csv(config.PROCESADOS / "split.csv", index_col="pozo")["conjunto"]
    for c in ("train", "val", "test"):
        for foto in (destino / "images" / c).glob("*.jpg"):
            pozo = foto.name.split("_")[0]
            assert conjunto[pozo] == c


def test_las_etiquetas_tienen_tantas_lineas_como_cajas(dataset):
    destino, _ = dataset
    cajas = datos.cargar_cajas()
    cajas["stem"] = cajas["imagen"].map(lambda x: Path(x).stem)
    cuantas = cajas.groupby("stem").size()
    for e in list((destino / "labels" / "train").glob("P07_*.txt"))[:20] + list((destino / "labels" / "val").glob("*.txt"))[:20]:
        assert len(e.read_text().strip().splitlines()) == cuantas[e.stem]


def test_data_yaml_apunta_al_dataset(dataset):
    destino, yaml = dataset
    texto = yaml.read_text()
    assert f"path: {destino.resolve()}" in texto and "rod_head" in texto


def test_batch_maximo_despeja_el_batch_de_la_memoria_medida():
    # memoria = 1 GB + 0,5 GB por foto a 640, y crece con el area de la foto
    filas = [{"modelo": "m", "imgsz": s, "batch": b, "oom": 0, "memoria_gb": 1 + 0.5 * b * (s / 640) ** 2}
             for s in (640, 1280) for b in (1, 2, 4)]
    tabla = entrenamiento.batch_maximo(pd.DataFrame(filas), memoria_gb=24, margen=0.9)
    assert tabla.loc["m", 640] == int((24 * 0.9 - 1) / 0.5)
    assert tabla.loc["m", 1280] == int((24 * 0.9 - 1) / 2)
