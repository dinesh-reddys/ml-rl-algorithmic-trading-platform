.PHONY: install install-full test lint train api compose-up

install:
	uv sync --extra dev

install-full:
	uv sync --extra dev --extra server --extra ml

test:
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest

lint:
	uv run ruff check .

train:
	uv run python scripts/train_demo.py

api:
	uv run --extra server uvicorn trading_platform.api.main:app --reload --host 0.0.0.0 --port 8000

compose-up:
	docker compose up --build
