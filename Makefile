.PHONY: setup test lint run bench ui docker-build docker-run

PYTHON ?= .venv/Scripts/python.exe

setup:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests

run:
	$(PYTHON) -m src.pipeline.run

bench:
	$(PYTHON) -m src.pipeline.run --benchmark

ui:
	$(PYTHON) -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t yubi-ps2-valuation:latest .

docker-run:
	docker run --rm yubi-ps2-valuation:latest
