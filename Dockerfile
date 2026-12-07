FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN useradd --create-home --uid 10001 app
WORKDIR /app

# Dependencies first so this layer is cached when only source changes.
COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

COPY pyproject.toml params.yaml ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "predictive_maintenance.api:app", "--host", "0.0.0.0", "--port", "8000"]
