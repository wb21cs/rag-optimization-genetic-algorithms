UV ?= uv
CONFIG ?=
SPLIT ?= dev
ARGS ?=

.PHONY: setup index eval ga ga-smoke demo demo-precompute test lint fmt models corpus-setup corpus corpus-smoke \
	pilot generate generate-status generate-finalize audit-sample audit-report deck

setup:
	$(UV) sync --all-groups

index:
	@$(UV) run ragopt-index $(ARGS)
	@echo "artifacts: data/index/"

eval:
	@$(UV) run ragopt-eval $(if $(CONFIG),--config "$(CONFIG)") --split "$(SPLIT)"
	@echo "artifacts: runs/"

ga:
	@$(UV) run ragopt-ga $(ARGS)
	@echo "artifacts: runs/ga/"

ga-smoke:
	@$(UV) run ragopt-ga --smoke $(ARGS)
	@echo "artifacts: runs/ga/"

demo:
	$(UV) run --group demo ragopt-demo $(ARGS)

demo-precompute:
	$(UV) run ragopt-demo --precompute-baseline $(ARGS)

test:
	$(UV) run pytest

lint:
	$(UV) run ruff format --check .
	$(UV) run ruff check .

fmt:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

deck:
	@$(UV) run --group slides python slides/build_deck.py $(ARGS)
	@echo "artifact: slides/defense.pptx"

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

pilot:
	$(UV) run python scripts/generate_questions.py pilot

generate:
	$(UV) run python scripts/generate_questions.py main

generate-status:
	$(UV) run python scripts/generate_questions.py status

generate-finalize:
	$(UV) run python scripts/generate_questions.py finalize $(if $(HUMAN_SET),--human-set "$(HUMAN_SET)")

audit-sample:
	$(UV) run python scripts/audit_questions.py sample

audit-report:
	$(UV) run python scripts/audit_questions.py report --write-manifest
