.PHONY: install test lint run
install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest -q

lint:
	ruff check app tests

run:
	python -m uvicorn app.main:app --reload
