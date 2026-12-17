VENV := .venv
BIN := $(VENV)/bin
DATA_URL := https://m4d.iti.gr/wp-content/uploads/2024/04/web_bot_detection_dataset.zip
DATA_DIR := data/raw/web_bot_detection_dataset

.PHONY: install lint format typecheck test check data eda train demo-model serve load docker-build docker-run clean

install:  ## окружение + dev-зависимости + git-хуки
	python3 -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install --group dev -e .
	$(BIN)/pre-commit install

lint:  ## линтер без правок
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:  ## автоисправления + форматирование
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

typecheck:
	$(BIN)/mypy

test:
	$(BIN)/pytest

check:  ## всё то же, что запустит CI
	$(BIN)/pre-commit run --all-files
	$(BIN)/pytest

data:  ## скачать открытый датасет в data/raw (в git не попадает)
	mkdir -p $(DATA_DIR)
	curl -L --fail -o $(DATA_DIR).zip $(DATA_URL)
	unzip -q -o $(DATA_DIR).zip -d $(DATA_DIR)

eda:  ## выполнить ноутбук EDA: графики в reports/figures, копия с выводами в build/
	$(BIN)/pip install --quiet --group eda
	$(BIN)/jupyter nbconvert --to notebook --execute --output-dir build notebooks/01_eda.ipynb

train:  ## обучить бейзлайны и модель: reports/metrics.json, графики, models/base_model.joblib
	$(BIN)/pip install --quiet --group train
	$(BIN)/python -m bot_detector.experiments

MODEL ?= models/base_model.joblib
USERS ?= 50
DURATION ?= 60s
HOST ?= http://localhost:8000
WORKERS ?= 3

demo-model:  ## модель-заглушка на случайных признаках: models/demo_model.joblib, только для проверки сервиса
	$(BIN)/python -m bot_detector.demo_model

serve:  ## поднять сервис скоринга локально на :8000
	OMP_NUM_THREADS=1 MODEL_PATH=$(MODEL) $(BIN)/uvicorn bot_detector.service:app --host 0.0.0.0 --port 8000 --workers $(WORKERS)

load:  ## нагрузочный тест против HOST (USERS, DURATION), CSV в reports/load/
	$(BIN)/pip install --quiet --group load
	mkdir -p reports/load
	$(BIN)/locust -f load/locustfile.py --headless -u $(USERS) -r $(USERS) -t $(DURATION) -H $(HOST) --csv reports/load/u$(USERS) --only-summary

docker-build:  ## образ сервиса без модели внутри, scikit-learn той же версии, что в .venv
	docker build --build-arg SKLEARN_VERSION=$$($(BIN)/python -c "import sklearn; print(sklearn.__version__)") -t bot-detector:latest .

docker-run:  ## сервис в контейнере, модель монтируется из ./models
	docker run --rm -p 8000:8000 -v $(PWD)/models:/app/models:ro -e MODEL_PATH=/app/$(MODEL) bot-detector:latest

clean:
	rm -rf .ruff_cache .mypy_cache .pytest_cache build dist *.egg-info
