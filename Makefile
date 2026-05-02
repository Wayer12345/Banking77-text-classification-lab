# Makefile — TransferLab project commands
# Run all commands from the project root with the venv activated.

PYTHON     := .venv/bin/python
PIP        := .venv/bin/pip
VENV_DIR   := .venv

.PHONY: install venv prepare train evaluate calibrate robustness serve suite lint format test clean

## ── Environment ────────────────────────────────────────────────────────────────

venv:
	python3 -m venv $(VENV_DIR)

install: venv
	$(PIP) install --upgrade pip setuptools wheel
	$(PIP) install -e ".[dev]"

## ── Pipeline ────────────────────────────────────────────────────────────────────

prepare:
	$(PYTHON) scripts/prepare_data.py

train:
	$(PYTHON) scripts/train.py --config $(CFG)

evaluate:
	$(PYTHON) scripts/evaluate.py --config $(CFG)

calibrate:
	$(PYTHON) scripts/calibrate.py --config $(CFG)

robustness:
	$(PYTHON) scripts/evaluate_robustness.py --config $(CFG)

serve:
	$(PYTHON) scripts/serve.py --config $(CFG)

suite:
	$(PYTHON) scripts/run_experiment_suite.py

## ── Quality ─────────────────────────────────────────────────────────────────────

lint:
	.venv/bin/ruff check transferlab/ scripts/ tests/

format:
	.venv/bin/black transferlab/ scripts/ tests/

test:
	.venv/bin/pytest tests/

## ── Misc ────────────────────────────────────────────────────────────────────────

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
