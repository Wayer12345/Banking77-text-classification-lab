# Makefile — TransferLab project commands
# Run all commands from the project root with the venv activated.

# PYTHONPATH is set explicitly so src/ is always visible regardless of
# whether the editable install .pth file was processed by Python.
PYTHON     := PYTHONPATH=$(CURDIR)/src .venv/bin/python
PIP        := .venv/bin/pip
VENV_DIR   := .venv

.PHONY: install venv prepare train evaluate calibrate robustness serve suite lint format test clean

## ── Environment ────────────────────────────────────────────────────────────────

venv:
	python3 -m venv $(VENV_DIR)

# After creating the venv we patch its activate script so that sourcing it
# also puts src/ on PYTHONPATH. The guard (grep) makes the step idempotent.
install: venv
	$(PIP) install --upgrade pip setuptools wheel
	$(PIP) install -e ".[dev]"
	@grep -qF 'transferlab-src' $(VENV_DIR)/bin/activate || \
		echo 'export PYTHONPATH="$$(dirname "$$VIRTUAL_ENV")/src:$$PYTHONPATH"  # transferlab-src' \
		>> $(VENV_DIR)/bin/activate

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
	.venv/bin/ruff check src/ scripts/ tests/

format:
	.venv/bin/black src/ scripts/ tests/

test:
	.venv/bin/pytest tests/

## ── Misc ────────────────────────────────────────────────────────────────────────

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
