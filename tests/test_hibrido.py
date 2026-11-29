import cv2
import numpy as np
import pytest

from src.hibrido import COLUMNAS, detectar
from src.hibrido import parametros as P
from src.hibrido.seguimiento import Seguidor, combinar
from src.hibrido.semillas import filtrar_por_x

FPS, ANCHO, ALTO, LADO = 30, 640, 480, 40
FONDO = cv2.cvtColor(cv2.resize(np.random.default_rng(42).integers(0, 256, (60, 80), np.uint8), (ANCHO, ALTO),
                                interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
YUGO = cv2.resize(np.random.default_rng(7).integers(0, 256, (8, 8, 3), np.uint8), (LADO, LADO),
                  interpolation=cv2.INTER_NEAREST)


def sube_y_baja(centro=240, amplitud=150, periodo_s=4, x=320):
    return lambda i: (x, centro + amplitud * np.sin(2 * np.pi * i / (FPS * periodo_s)))


def visible(x, y):
    return LADO / 2 <= y <= ALTO - LADO / 2 and LADO / 2 <= x <= ANCHO - LADO / 2


def crear_video(ruta, posicion, n=240):
    """Fondo con textura y un cuadrado que se mueve según `posicion(i)`. Se dibuja aunque salga en parte del cuadro."""
    escritor = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (ANCHO, ALTO))
    for i in range(n):
        cuadro = FONDO.copy()
        x, y = (int(round(v)) for v in posicion(i))
        x0, y0 = x - LADO // 2, y - LADO // 2
        a, b = max(0, x0), max(0, y0)
        c, d = min(ANCHO, x0 + LADO), min(ALTO, y0 + LADO)
        if a < c and b < d:
            cuadro[b:d, a:c] = YUGO[b - y0:d - y0, a - x0:c - x0]
        escritor.write(cuadro)
    escritor.release()
    return ruta


class YoloFalso:
    """Ve el cuadrado donde está, siempre que esté entero dentro del cuadro.

    `no_ve` son cuadros donde no ve nada y `falsas` cuadros donde ve otra cosa: {cuadro: (cx, cy)}. Las llamadas
    llegan en orden, una cada PASO_YOLO cuadros, así que el número de llamada dice el cuadro.
    """
    descripcion = {"pesos": "falso"}

    def __init__(self, posicion, no_ve=(), falsas=None, solo=None):
        self.posicion, self.no_ve, self.falsas, self.solo = posicion, set(no_ve), falsas or {}, solo
        self.llamadas = 0

    def mejor_caja(self, cuadro):
        i = self.llamadas * P.PASO_YOLO
        self.llamadas += 1
        if i in self.falsas:
            return 0.95, (*self.falsas[i], LADO, LADO)
        x, y = self.posicion(i)
        if i in self.no_ve or (self.solo is not None and i not in self.solo) or not visible(x, y):
            return 0.0, None
        return 0.9, (x, y, LADO, LADO)


def chequear_tabla(tabla, n):
    """Lo que vale para cualquier video: una fila por cuadro y nunca una posición sin detección."""
    assert list(tabla.columns) == COLUMNAS and len(tabla) == n
    sin = tabla.estado == "sin_deteccion"
    assert tabla.loc[sin, ["x", "y", "w", "h"]].isna().all().all()
    assert tabla.loc[~sin, ["x", "y", "w", "h"]].notna().all().all()
    assert tabla.loc[sin, "motivo"].isin(["puntaje_bajo", "no_coinciden", "borde", "sin_semillas"]).all()
    assert tabla.loc[~sin, "motivo"].isna().all()
    assert tabla.loc[tabla.cuadro % P.PASO_YOLO != 0, "yolo_conf"].isna().all()
    assert tabla.loc[tabla.cuadro % P.PASO_YOLO == 0, "yolo_conf"].notna().all()


def error(tabla, posicion):
    hay = tabla[tabla.estado != "sin_deteccion"]
    real = np.array([posicion(i) for i in hay.cuadro])
    return np.hypot(hay.x - real[:, 0], hay.y - real[:, 1])


def test_sigue_el_yugo_en_todos_los_cuadros(tmp_path):
    posicion = sube_y_baja()
    avances = []
    tabla, datos = detectar(crear_video(tmp_path / "v.mp4", posicion), progreso=avances.append,
                            detector=YoloFalso(posicion))
    chequear_tabla(tabla, 240)
    assert (tabla.estado != "sin_deteccion").all()
    assert set(tabla.loc[tabla.estado == "yolo", "cuadro"] % P.PASO_YOLO) == {0}
    assert (tabla.loc[tabla.estado == "plantilla", "plantilla_puntaje"] >= P.PUNTAJE_MINIMO).all()
    assert error(tabla, posicion).max() < 2
    assert avances == sorted(avances) and avances[-1] == 1.0
    assert datos["cuadros"] == 240 and datos["semillas"]["validas"] == 48 and datos["modelo"] == {"pesos": "falso"}


def test_yolo_conf_es_cero_donde_corrio_y_no_vio_nada(tmp_path):
    posicion = sube_y_baja()
    tabla, _ = detectar(crear_video(tmp_path / "v.mp4", posicion), detector=YoloFalso(posicion, no_ve={50, 100}))
    chequear_tabla(tabla, 240)
    assert (tabla.loc[[50, 100], "yolo_conf"] == 0).all()
    assert (tabla.loc[[50, 100], "estado"] == "plantilla").all()  # la plantilla lo encuentra igual


def test_con_el_yugo_fuera_de_cuadro_no_hay_posicion(tmp_path):
    posicion = sube_y_baja(centro=150, amplitud=220)  # arriba sale del cuadro
    tabla, _ = detectar(crear_video(tmp_path / "v.mp4", posicion), detector=YoloFalso(posicion))
    chequear_tabla(tabla, 240)
    fuera = np.array([posicion(i)[1] < -LADO / 2 for i in range(240)])
    assert fuera.sum() > 20
    assert (tabla.estado[fuera] == "sin_deteccion").all()
    lejos_del_borde = np.array([LADO <= posicion(i)[1] for i in range(240)])
    assert (tabla.estado[lejos_del_borde] != "sin_deteccion").mean() > 0.95
    assert error(tabla, posicion).max() < 2


def test_una_semilla_lejos_en_x_se_descarta(tmp_path):
    posicion = sube_y_baja()
    tabla, datos = detectar(crear_video(tmp_path / "v.mp4", posicion),
                            detector=YoloFalso(posicion, falsas={60: (100, 240)}))
    chequear_tabla(tabla, 240)
    assert tabla.loc[60, "estado"] == "plantilla" and abs(tabla.loc[60, "x"] - 320) < 2
    assert datos["semillas"]["candidatas"] - datos["semillas"]["tras_regla_x"] == 1


def test_un_video_donde_yolo_no_ve_nada_no_es_un_error(tmp_path):
    posicion = sube_y_baja()
    tabla, datos = detectar(crear_video(tmp_path / "v.mp4", posicion, n=60), detector=YoloFalso(posicion, solo=set()))
    chequear_tabla(tabla, 60)
    assert (tabla.motivo == "sin_semillas").all()
    assert (tabla.loc[tabla.cuadro % P.PASO_YOLO == 0, "yolo_conf"] == 0).all()
    assert datos["semillas"]["validas"] == 0 and datos["franja_x"] is None


def test_una_sola_semilla_alcanza_para_seguir_el_video(tmp_path):
    posicion = sube_y_baja()
    tabla, _ = detectar(crear_video(tmp_path / "v.mp4", posicion), detector=YoloFalso(posicion, solo={100}))
    chequear_tabla(tabla, 240)
    assert (tabla.estado != "sin_deteccion").mean() > 0.9
    assert error(tabla, posicion).max() < 3


def test_lo_que_no_entra_en_memoria_igual_se_sigue_hacia_adelante(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "MAXIMO_TRAMO_S", 1.0)  # 30 cuadros, y las semillas están a 200
    posicion = sube_y_baja()
    tabla, _ = detectar(crear_video(tmp_path / "v.mp4", posicion), detector=YoloFalso(posicion, solo={0, 200}))
    chequear_tabla(tabla, 240)
    assert (tabla.estado != "sin_deteccion").mean() > 0.95
    assert error(tabla, posicion).max() < 3


def test_un_archivo_que_no_es_video_es_un_error(tmp_path):
    (tmp_path / "v.mp4").write_text("esto no es un video")
    with pytest.raises(ValueError, match="leer"):
        detectar(tmp_path / "v.mp4", detector=YoloFalso(sube_y_baja()))


@pytest.mark.parametrize("adelante, atras, estado, motivo", [
    ((100, 200, 0.9), (101, 201, 0.8), "plantilla", None),
    ((100, 200, 0.9), (100, 260, 0.8), "sin_deteccion", "no_coinciden"),
    ((100, 200, 0.4), (100, 201, 0.3), "sin_deteccion", "puntaje_bajo"),
    (None, None, "sin_deteccion", "borde"),
    (None, (100, 200, 0.7), "plantilla", None),
])
def test_combinar_las_dos_busquedas(adelante, atras, estado, motivo):
    e, m, cx, cy, puntaje, cual = combinar(adelante, 40, atras, 40)
    assert (e, m) == (estado, motivo)
    assert (cx is None) == (estado != "plantilla")


def test_combinar_se_queda_con_la_de_mayor_puntaje():
    assert combinar((100, 200, 0.6), 40, (102, 202, 0.9), 40)[2:] == (102, 202, 0.9, "atras")


def test_el_seguidor_se_pierde_al_salir_de_la_imagen():
    cuadro = cv2.cvtColor(FONDO, cv2.COLOR_BGR2GRAY)
    seguidor = Seguidor(cuadro, (30, 30, LADO, LADO))
    seguidor.vx, seguidor.vy = -200, 0  # va derecho contra el borde izquierdo
    assert seguidor.paso(cuadro) is None and seguidor.perdido


def test_la_regla_de_x_saca_solo_la_corrida_y_no_actua_con_pocas_semillas():
    candidatas = {k: (320 + (300 if k == 50 else 0), 240, LADO, LADO) for k in range(0, 200, 10)}
    assert set(candidatas) - set(filtrar_por_x(candidatas, FPS)) == {50}
    pocas = {0: (320, 240, LADO, LADO), 10: (900, 240, LADO, LADO)}
    assert filtrar_por_x(pocas, FPS) == pocas


def test_el_detector_con_memoria_repite_sin_volver_a_correr_yolo():
    from src.notebooks.medir_hibrido import DetectorConMemoria

    class Contador:
        descripcion = {"pesos": "contador"}
        llamadas = 0

        def mejor_caja(self, cuadro):
            self.llamadas += 1
            return 0.9, (self.llamadas, 0, 10, 10)

    base = Contador()
    d = DetectorConMemoria(base)
    d.video("a")
    primera = [d.mejor_caja(None) for _ in range(3)]
    d.video("a")
    segunda = [d.mejor_caja(None) for _ in range(3)]
    assert primera == segunda and base.llamadas == 3
    d.video("b")
    assert d.mejor_caja(None)[1][0] == 4


def test_interpolar_va_en_linea_recta_y_no_extrapola():
    from src.notebooks.medir_hibrido import interpolar
    cajas = {10: (100.0, 200.0, 40.0, 40.0), 20: (110.0, 300.0, 40.0, 50.0)}
    assert interpolar(cajas, 10) == cajas[10]
    assert interpolar(cajas, 15) == pytest.approx((105.0, 250.0, 40.0, 45.0))
    assert interpolar(cajas, 5) is None and interpolar(cajas, 25) is None


def test_el_detector_de_tabla_devuelve_lo_de_cada_paso_en_orden():
    from src.notebooks.medir_hibrido import DetectorDeTabla
    por_cuadro = [(k / 100, (k, 0, 1, 1)) for k in range(20)]
    d = DetectorDeTabla(por_cuadro, 5, {"pesos": "x"})
    assert [d.mejor_caja(None)[0] for _ in range(4)] == [0.0, 0.05, 0.10, 0.15]
