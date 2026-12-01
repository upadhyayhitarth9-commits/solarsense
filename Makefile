# Shortcuts for the commands we run all the time. `make help` lists them.
.PHONY: help install-dev lint format test check splits

help:
	@echo "install-dev  install the package + dev tools, set up pre-commit hooks"
	@echo "lint         ruff lint + format check (what CI runs)"
	@echo "format       auto-fix lint issues and format the code"
	@echo "test         run the test suite"
	@echo "check        lint + test: run before every push"
	@echo "splits       build the frozen split: make splits DOWNLOAD_DIR=/path/to/download"

install-dev:
	pip install -e ".[dev]"
	pre-commit install

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

test:
	pytest

check: lint test

splits:
	python scripts/make_splits.py --download-dir "$(DOWNLOAD_DIR)" --out splits
