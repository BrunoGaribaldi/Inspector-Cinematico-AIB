# Worker de inferencia: torch con CUDA y los pesos del modelo
FROM python:3.12-slim
WORKDIR /app
# Librerías del sistema que necesita opencv-python, y ffmpeg para el video con las detecciones
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-entrenamiento.txt requirements-worker.txt ./
RUN pip install --no-cache-dir -r requirements-worker.txt --extra-index-url https://download.pytorch.org/whl/cu130
COPY src ./src
COPY servicios ./servicios
COPY models/corridas/yolo26m_1536_b6_v3/weights/best.pt ./models/corridas/yolo26m_1536_b6_v3/weights/best.pt
RUN useradd --uid 1000 --create-home app && mkdir /datos && chown app /datos
USER app
# Ultralytics no tiene que enviar estadísticas ni instalar paquetes por su cuenta
ENV DATOS=/datos PYTHONUNBUFFERED=1 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR=/tmp/ultralytics
CMD ["python", "-m", "servicios.worker"]
