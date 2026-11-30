# API: sin torch ni GPU
FROM python:3.12-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src ./src
COPY servicios ./servicios
COPY scripts ./scripts
# Mismo usuario que el worker, porque comparten el volumen de datos
RUN useradd --uid 1000 --create-home app && mkdir /datos && chown app /datos
USER app
ENV DATOS=/datos PYTHONUNBUFFERED=1
CMD ["uvicorn", "servicios.api:app", "--host", "0.0.0.0", "--port", "8000"]
