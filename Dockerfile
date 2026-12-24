# Сервис скоринга. Модели в образе нет: она монтируется в /app/models (make docker-run)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/models/base_model.joblib \
    WORKERS=3 \
    OMP_NUM_THREADS=1

WORKDIR /app
RUN pip install --upgrade pip && useradd --create-home --uid 1000 app

# Та же версия scikit-learn, что при обучении: make docker-build берёт её из .venv.
# С другой версией сервис не загрузит модель и не станет готов (/ready 503)
ARG SKLEARN_VERSION
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --group serve . ${SKLEARN_VERSION:+scikit-learn==$SKLEARN_VERSION}

USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/ready')"

CMD ["sh", "-c", "uvicorn bot_detector.service:app --host 0.0.0.0 --port 8000 --workers ${WORKERS}"]
