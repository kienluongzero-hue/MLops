FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/artifacts/model.joblib \
    PREDICTION_LOG=/app/logs/predictions.jsonl

WORKDIR /app
COPY pyproject.toml requirements-api.txt ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements-api.txt && pip install --no-cache-dir --no-deps . \
    && useradd --create-home --uid 1000 app && mkdir -p /app/artifacts /app/logs && chown app:app /app/logs

USER app
EXPOSE 8000
# The slim image has no curl; the standard library is enough for a health probe.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "predictive_maintenance.api:app", "--host", "0.0.0.0", "--port", "8000"]
