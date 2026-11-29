"""S3 y SQS contra un AWS simulado (moto). No se conecta a ninguna cuenta."""
import json

import pytest

pytest.importorskip("moto")
pytest.importorskip("fastapi")

import boto3
from fastapi.testclient import TestClient
from moto import mock_aws

from scripts import simular_flighthub
from servicios import api
from servicios.almacen import crear_almacen
from servicios.aws import AlmacenS3, recibir_y_atender
from servicios.worker import atender, pendientes
from tests.test_pipeline import crear_video
from tests.test_worker import procesar_falso

REGION = "us-east-2"
CLAVE = "entrada/TESTEO_MVP-prueba.mov"


@pytest.fixture
def aws(monkeypatch):
    # Credenciales falsas, para que nada pueda salir hacia una cuenta real
    for variable in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(variable, "falso")
    monkeypatch.setenv("AWS_DEFAULT_REGION", REGION)
    monkeypatch.setenv("MODO", "s3")
    monkeypatch.setenv("BUCKET_ENTRADA", "videos-de-prueba")
    monkeypatch.setenv("BUCKET_SALIDA", "resultados-de-prueba")
    monkeypatch.delenv("PREFIJO", raising=False)
    monkeypatch.delenv("COLA_DEMO_URL", raising=False)
    with mock_aws():
        s3 = boto3.client("s3")
        for bucket in ("videos-de-prueba", "resultados-de-prueba"):
            s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": REGION})
        yield s3


@pytest.fixture
def almacen(aws, tmp_path):
    a = crear_almacen()
    a.subir(crear_video(tmp_path / "v.mp4", segundos=1), CLAVE)
    return a


def claves(s3, bucket):
    return [o["Key"] for o in s3.list_objects_v2(Bucket=bucket).get("Contents", [])]


def test_todo_queda_bajo_el_prefijo_y_cada_cosa_en_su_bucket(aws, almacen):
    aws.put_object(Bucket="videos-de-prueba", Key="entrada/ajeno.mp4", Body=b"de otro sistema")
    # Aun dentro del prefijo, sin la marca no se toma
    aws.put_object(Bucket="videos-de-prueba", Key="demo-facultad/entrada/DJI_real.mp4", Body=b"sin marca")
    assert pendientes(almacen) == [CLAVE]
    assert atender(almacen, CLAVE, procesar_falso)
    assert pendientes(almacen) == []
    assert sorted(claves(aws, "videos-de-prueba")) == [
        "demo-facultad/entrada/DJI_real.mp4", "demo-facultad/" + CLAVE, "entrada/ajeno.mp4"]
    assert all(c.startswith("demo-facultad/salida/TESTEO_MVP-prueba/") for c in claves(aws, "resultados-de-prueba"))
    assert almacen.leer_json("salida/TESTEO_MVP-prueba/resultado.json")["spm"] == 6.0
    assert almacen.leer_bytes("salida/TESTEO_MVP-prueba/pmi.jpg") is None


def test_no_se_puede_usar_la_raiz_de_un_bucket(aws):
    with pytest.raises(ValueError, match="prefijo"):
        AlmacenS3("a", "b", "/")


def test_lo_que_se_sube_desde_la_web_o_el_simulador_nunca_queda_como_mp4_en_la_entrada(aws, tmp_path, capsys):
    video = crear_video(tmp_path / "vuelo.MP4", segundos=1)
    simular_flighthub.main([str(video)])
    respuesta = TestClient(api.app).post("/api/inspecciones", files={"archivo": ("v.mp4", video.read_bytes())})
    assert respuesta.status_code == 202
    subidas = claves(aws, "videos-de-prueba")
    assert len(subidas) == 2 and all(c.endswith(".mov") for c in subidas)
    assert ".mov" in capsys.readouterr().out
    assert f"demo-facultad/entrada/{respuesta.json()['id']}.mov" in subidas
    assert len(pendientes(crear_almacen())) == 2


def test_los_resultados_no_pueden_ir_al_bucket_de_entrada(aws):
    with pytest.raises(ValueError, match="bucket de entrada"):
        AlmacenS3("mismo", "mismo", "demo-facultad/")


def test_la_api_muestra_el_resultado_y_redirige_el_video(almacen):
    atender(almacen, CLAVE, procesar_falso)
    cliente = TestClient(api.app)
    assert cliente.get("/api/inspecciones/TESTEO_MVP-prueba").json()["estado"] == "listo"
    respuesta = cliente.get("/api/inspecciones/TESTEO_MVP-prueba/video", follow_redirects=False)
    assert respuesta.status_code == 307
    destino = respuesta.headers["location"]
    assert "resultados-de-prueba.s3" in destino and "demo-facultad/salida/TESTEO_MVP-prueba/video.mp4" in destino
    assert "X-Amz-Signature" in destino


def test_un_fallo_de_s3_da_503(aws, monkeypatch):
    monkeypatch.setenv("BUCKET_ENTRADA", "no-existe")
    cliente = TestClient(api.app, raise_server_exceptions=False)
    assert cliente.get("/api/inspecciones").status_code == 503


@pytest.fixture
def cola(aws):
    sqs = boto3.client("sqs")
    return sqs, sqs.create_queue(QueueName="demo")["QueueUrl"]


def test_con_cola_propia_cada_video_subido_se_anuncia_y_se_procesa(aws, cola, monkeypatch, tmp_path):
    sqs, url = cola
    monkeypatch.setenv("COLA_DEMO_URL", url)
    video = crear_video(tmp_path / "vuelo.mp4", segundos=1)
    simular_flighthub.main([str(video)])
    almacen = crear_almacen()
    almacen.escribir_json("salida/x/estado.json", {})  # los resultados no generan avisos
    [clave] = pendientes(almacen)
    atendidas = []
    recibir_y_atender(sqs, url, almacen, lambda a, c: atendidas.append(c) or True, espera=0)
    assert atendidas == [clave] and clave.endswith(".mov")
    assert "Messages" not in sqs.receive_message(QueueUrl=url, WaitTimeSeconds=0, VisibilityTimeout=0)


def test_no_se_acepta_una_cola_que_no_sea_de_la_demo(aws):
    with pytest.raises(ValueError, match="no es de la demo"):
        AlmacenS3("a", "b", "demo-facultad/", cola="https://sqs.us-east-2.amazonaws.com/1/otra-sqs")


def aviso(clave, bucket="videos-de-prueba"):
    return json.dumps({"Records": [{"s3": {"bucket": {"name": bucket}, "object": {"key": clave}}}]})


def entregar(cola, almacen, cuerpo, resultado=True):
    """Manda un mensaje, lo procesa y devuelve lo atendido y cuántos mensajes quedan."""
    sqs, url = cola
    sqs.send_message(QueueUrl=url, MessageBody=cuerpo)
    atendidas = []
    recibir_y_atender(sqs, url, almacen, lambda a, c: atendidas.append(c) or resultado, espera=0)
    atributos = sqs.get_queue_attributes(QueueUrl=url, AttributeNames=["All"])["Attributes"]
    quedan = int(atributos["ApproximateNumberOfMessages"]) + int(atributos["ApproximateNumberOfMessagesNotVisible"])
    return atendidas, quedan


def test_un_aviso_propio_se_atiende_y_se_borra(cola, almacen):
    # La clave llega codificada como URL
    assert entregar(cola, almacen, aviso("demo-facultad%2Fentrada%2FTESTEO_MVP-prueba.mov")) == ([CLAVE], 0)


def test_si_el_proceso_falla_el_mensaje_no_se_borra(cola, almacen):
    assert entregar(cola, almacen, aviso("demo-facultad/" + CLAVE), resultado=False) == ([CLAVE], 1)


@pytest.mark.parametrize("cuerpo", [
    aviso("entrada/ajeno.mp4"), aviso("demo-facultad/entrada/TESTEO_MVP-v.mp4", bucket="otro"),
    aviso("demo-facultad/entrada/DJI_real.mp4"),
    "no es json", '{"Message": "envuelto por otro servicio"}', "[1]",
])
def test_un_mensaje_ajeno_no_se_atiende_ni_se_borra(cola, almacen, cuerpo):
    assert entregar(cola, almacen, cuerpo) == ([], 1)


def test_el_aviso_de_prueba_de_s3_se_descarta(cola, almacen):
    assert entregar(cola, almacen, '{"Event": "s3:TestEvent"}') == ([], 0)
