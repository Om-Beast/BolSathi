.PHONY: install dev test lint run load-test eval-router docker

install:
	pip install -e ".[dev]"

run:            ## offline demo with simulated providers
	BOLSATHI_PROVIDER_MODE=fake uvicorn app.main:app --reload

dev:            ## real providers from .env
	uvicorn app.main:app --reload

test:
	pytest -q

lint:
	ruff check .

load-test:
	python evals/load_test.py --spawn --sessions 50 --turns 3

eval-router:
	python evals/router_eval.py

docker:
	docker compose up --build
