# Makefile — TransferLab project commands
# Run all commands from the project root with the venv activated:
#   source .venv/bin/activate

PYTHON       ?= python
CONFIG       ?= configs/full_finetune.yaml
SUITE_CONFIGS ?= configs/full_finetune.yaml configs/frozen_encoder.yaml configs/gradual_unfreezing.yaml configs/lora.yaml configs/dapt_then_finetune.yaml
SUMMARY_PATH ?= artifacts/reports/experiment_summary.csv
HOST         ?= 0.0.0.0
PORT         ?= 8000
TEXT         ?= "The team won the match after a dramatic finish."

.PHONY: install install-frozen \
        test lint format format-check typecheck check \
        prepare-data \
        train dapt evaluate analyze-errors calibrate robustness \
        predict serve \
        suite suite-skip-train suite-skip-dapt \
        pipeline clean-cache clean-artifacts \
        docker-build docker-run docker-compose-up docker-compose-down \
        help

# ── Setup ────────────────────────────────────────────────────────────────────

install:
	pip install -r requirements.txt
	pip install -e .

install-frozen:
	pip install -r requirements.txt
	pip install -e . --no-deps

# ── Quality ──────────────────────────────────────────────────────────────────

test:
	pytest

lint:
	ruff check .

format:
	black .
	ruff check . --fix

format-check:
	black --check .
	ruff check .

typecheck:
	mypy transferlab

check: format-check lint typecheck test

# ── Data ─────────────────────────────────────────────────────────────────────

prepare-data:
	$(PYTHON) scripts/prepare_data.py --config configs/base.yaml

# ── Training / Evaluation ────────────────────────────────────────────────────

train:
	$(PYTHON) scripts/train.py --config $(CONFIG)

dapt:
	$(PYTHON) scripts/run_dapt.py --config $(CONFIG)

evaluate:
	$(PYTHON) scripts/evaluate.py --config $(CONFIG)

analyze-errors:
	$(PYTHON) scripts/analyze_errors.py --config $(CONFIG)

calibrate:
	$(PYTHON) scripts/calibrate.py --config $(CONFIG)

robustness:
	$(PYTHON) scripts/evaluate_robustness.py --config $(CONFIG)

# ── Inference / Serving ──────────────────────────────────────────────────────

predict:
	$(PYTHON) scripts/predict.py --config $(CONFIG) --text $(TEXT)

serve:
	$(PYTHON) scripts/serve.py --config $(CONFIG) --host $(HOST) --port $(PORT)

# ── Experiment Suite ─────────────────────────────────────────────────────────

suite:
	$(PYTHON) -m scripts.run_experiment_suite --configs $(SUITE_CONFIGS) --summary-path $(SUMMARY_PATH)

suite-skip-train:
	$(PYTHON) -m scripts.run_experiment_suite --configs $(SUITE_CONFIGS) --summary-path $(SUMMARY_PATH) --skip-train

suite-skip-dapt:
	$(PYTHON) -m scripts.run_experiment_suite --configs $(SUITE_CONFIGS) --summary-path $(SUMMARY_PATH) --skip-dapt

# ── Convenience ──────────────────────────────────────────────────────────────

pipeline:
	$(MAKE) prepare-data
	$(MAKE) train CONFIG=$(CONFIG)
	$(MAKE) evaluate CONFIG=$(CONFIG)
	$(MAKE) analyze-errors CONFIG=$(CONFIG)
	$(MAKE) calibrate CONFIG=$(CONFIG)
	$(MAKE) robustness CONFIG=$(CONFIG)

clean-cache:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -prune -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -prune -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -prune -exec rm -rf {} +

clean-artifacts:
	rm -rf artifacts/models artifacts/reports artifacts/calibrators artifacts/dapt

# ── Docker ────────────────────────────────────────────────────────────────────

docker-build:
	docker build -t transferlab-api:latest .

docker-run:
	docker run --rm \
		-p 8000:8000 \
		-v "$(PWD)/artifacts:/app/artifacts:ro" \
		-v "$(PWD)/data:/app/data:ro" \
		transferlab-api:latest

docker-compose-up:
	docker compose -f docker-compose.example.yml up --build

docker-compose-down:
	docker compose -f docker-compose.example.yml down

# ── Help ─────────────────────────────────────────────────────────────────────

help:
	@echo ""
	@echo "TransferLab — available make commands"
	@echo "======================================"
	@echo ""
	@echo "Setup"
	@echo "  make install               Install all dependencies (pip + editable package)"
	@echo "  make install-frozen        Install from requirements.txt without resolving deps"
	@echo ""
	@echo "Quality"
	@echo "  make test                  Run pytest"
	@echo "  make lint                  Run ruff linter"
	@echo "  make format                Auto-format with black and ruff --fix"
	@echo "  make format-check          Check formatting without modifying files"
	@echo "  make typecheck             Run mypy on transferlab/"
	@echo "  make check                 format-check + lint + typecheck + test"
	@echo ""
	@echo "Data"
	@echo "  make prepare-data          Build train/val/test splits from raw data"
	@echo ""
	@echo "Training / Evaluation  (CONFIG=configs/full_finetune.yaml)"
	@echo "  make train                 Train classifier for the given config"
	@echo "  make dapt                  Run domain-adaptive MLM pretraining"
	@echo "  make evaluate              Evaluate model on test set"
	@echo "  make analyze-errors        Generate error analysis report"
	@echo "  make calibrate             Fit temperature scaling, report ECE"
	@echo "  make robustness            Evaluate on noisy robustness test sets"
	@echo ""
	@echo "Inference / Serving"
	@echo "  make predict TEXT=\"...\"    Run single-text prediction"
	@echo "  make serve                 Start FastAPI inference service"
	@echo ""
	@echo "Experiment Suite"
	@echo "  make suite                 Run all strategy configs end-to-end"
	@echo "  make suite-skip-train      Suite without training step"
	@echo "  make suite-skip-dapt       Suite without DAPT step"
	@echo ""
	@echo "Convenience"
	@echo "  make pipeline              prepare-data → train → evaluate → … (full run)"
	@echo "  make clean-cache           Remove __pycache__, .pytest_cache, etc."
	@echo "  make clean-artifacts       Remove artifacts/models, reports, calibrators, dapt"
	@echo ""
	@echo "Docker"
	@echo "  make docker-build          Build the inference Docker image"
	@echo "  make docker-run            Run the container with artifacts/data volumes mounted"
	@echo "  make docker-compose-up     Build and start via docker-compose.example.yml"
	@echo "  make docker-compose-down   Stop and remove docker-compose services"
	@echo ""
