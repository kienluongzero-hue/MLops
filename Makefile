.PHONY: setup data train test lint api docker compose report monitor-demo batch mlflow-ui clean

VENV ?= .venv
PY := $(VENV)/bin/python
# dvc.yaml runs plain `python -m ...`; put the project venv first so make works without `source .venv/bin/activate`.
VENV_PATH := $(abspath $(VENV))/bin:$(PATH)

setup:
	python3 -m venv $(VENV)
	$(PY) -m pip install -e ".[train,report,dev]"

data:
	$(PY) -m predictive_maintenance.data

train:
	PATH="$(VENV_PATH)" $(VENV)/bin/dvc repro

test:
	$(PY) -m pytest --cov=predictive_maintenance

lint:
	$(VENV)/bin/ruff check src tests && $(VENV)/bin/ruff format --check src tests

api:
	$(VENV)/bin/uvicorn predictive_maintenance.api:app --host 127.0.0.1 --port 8000

docker:
	docker build -t predictive-maintenance-api .
	docker run --rm -p 8000:8000 -v "$(CURDIR)/artifacts:/app/artifacts:ro" predictive-maintenance-api

compose:
	# docker build first: `docker compose up --build` needs the buildx plugin, which is not always installed
	docker build -t predictive-maintenance-api .
	docker compose up -d --no-build

monitor-demo:
	$(PY) -m predictive_maintenance.simulate --output data/monitoring/normal.csv
	$(PY) -m predictive_maintenance.simulate --drift --output data/monitoring/drifted.csv
	$(PY) -m predictive_maintenance.monitor --current data/monitoring/normal.csv --model artifacts/model.joblib --output artifacts/monitoring/normal.json --log-mlflow
	-$(PY) -m predictive_maintenance.monitor --current data/monitoring/drifted.csv --model artifacts/model.joblib --output artifacts/monitoring/drifted.json --log-mlflow --fail-on-alert

batch:
	$(PY) -m predictive_maintenance.predict --input $(IN) --output $(OUT)

mlflow-ui:
	$(VENV)/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db

report:
	$(PY) -m predictive_maintenance.report

clean:
	rm -rf .pytest_cache .ruff_cache .coverage mlruns mlflow.db artifacts data/raw
