UV ?= uv
CONFIG ?=
SPLIT ?= dev
ARGS ?=

.PHONY: setup index eval test lint fmt models corpus-setup corpus corpus-smoke

setup:
	$(UV) sync --all-groups

index:
	@$(UV) run ragopt-index $(ARGS)
	@echo "artifacts: data/index/"

eval:
	@$(UV) run ragopt-eval $(if $(CONFIG),--config "$(CONFIG)") --split "$(SPLIT)"
	@echo "artifacts: runs/"

test:
	$(UV) run pytest

lint:
	$(UV) run ruff format --check .
	$(UV) run ruff check .

fmt:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

models:
	@echo "config: config/models.toml"
	@$(UV) run python -m ragopt.cli.models

corpus-setup:
	python3 corpus/fetch.py
	python3 corpus/setup.py

corpus:
	python3 corpus/fetch.py
	uv run --no-project corpus/extract.py

corpus-smoke:
	uv run --no-project corpus/extract.py --smoke-only
