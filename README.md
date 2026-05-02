# TransferLab — Banking77 Intent Classification

A production-grade NLP system for intent classification using BERT-based transfer learning strategies.

## TL;DR

End-to-end NLP pipeline for text classification with:

- multiple transfer learning strategies (full fine-tune, frozen encoder, LoRA, DAPT)
- calibration (temperature scaling + ECE)
- robustness evaluation (noise injection)
- production-ready inference (CLI + FastAPI)

Run full benchmark:

```bash
make suite
```

Results → `artifacts/reports/experiment_summary.csv`

## Overview

This project benchmarks multiple transfer learning approaches on the [Banking77 dataset](https://huggingface.co/datasets/PolyAI/banking77) (77 intent categories, ~13k customer service queries in the banking domain).

Goal: compare transfer learning strategies under identical conditions.


| Strategy             | Description                                   |
| -------------------- | --------------------------------------------- |
| `frozen_encoder`     | Classifier head only, encoder frozen          |
| `full_finetune`      | Full BERT fine-tuning                         |
| `gradual_unfreezing` | Progressive layer unfreezing during training  |
| `lora`               | Parameter-efficient fine-tuning via LoRA/PEFT |
| `dapt_then_finetune` | Domain-adaptive pretraining → classification  |


## Features

- Multiple transfer learning strategies:
  - full fine-tuning
  - frozen encoder
  - gradual unfreezing
  - LoRA (PEFT)
  - DAPT + fine-tuning
- **Config-driven DistilBERT training** — fixed seeds (Python / NumPy / PyTorch), stratified splits, full artifact persistence (model, tokenizer, label mapping, strategy summary)
- **Calibration** — temperature scalar fitted on validation logits; ECE and MCE reported before/after scaling with per-bin confidence statistics
- **Robustness evaluation** — 5 noise transformations (character typos, word dropout, truncation, punctuation removal, clean baseline); per-noise accuracy, coverage, macro F1, and absolute drop vs. clean
- **Error analysis** — high-confidence misclassifications, low-confidence correct predictions, per-class failure summary, confusion pairs, worst-performing classes
- **CLI inference** — single-text or file-based batch prediction with JSON/JSONL output and optional device override
- **FastAPI serving layer** — `/predict`, `/health`, `/readiness` endpoints; Pydantic-validated schemas; launched via uvicorn
- **Experiment suite** — orchestrates DAPT → train → evaluate → error analysis → calibrate → robustness for all 5 configs; aggregates all metrics into `experiment_summary.csv`

## Results

All experiment results are aggregated into:

```
artifacts/reports/experiment_summary.csv
```


| Metric                  | full_finetune | frozen_encoder | gradual_unfreezing | lora  | dapt_finetune |
| ----------------------- | ------------- | -------------- | ------------------ | ----- | ------------- |
| `trainable_ratio`       | 1.000         | 0.010          | 0.221              | 0.012 | 1.000         |
| `accuracy`              | 0.866         | 0.092          | 0.761              | 0.687 | 0.875         |
| `f1_macro`              | 0.851         | 0.044          | 0.726              | 0.656 | 0.863         |
| `ece_before`            | 0.345         | 0.180          | 0.391              | 0.424 | 0.524         |
| `ece_after`             | 0.018         | 0.069          | 0.030              | 0.025 | 0.014         |
| `typos_accuracy`        | 0.286         | 0.000          | 0.043              | 0.348 | 0.641         |
| `word_dropout_accuracy` | 0.454         | 0.000          | 0.088              | 0.506 | 0.763         |


## Setup

**Python version:** 3.12.x

```bash
# Clone the repo
git clone <repo-url> && cd BBC-news-classification-lab

# Create and activate venv
python -m venv .venv
source .venv/bin/activate

# Install all dependencies
make install
```

All commands must be run from the project root.

**Dataset:** Banking77 is available on [Hugging Face](https://huggingface.co/datasets/PolyAI/banking77). Download it and place the CSV at `data/raw/banking77.csv`:

```bash
pip install datasets
python - <<'EOF'
from datasets import load_dataset
import pandas as pd, pathlib

ds = load_dataset("PolyAI/banking77")
df = pd.concat([ds["train"].to_pandas(), ds["test"].to_pandas()])
pathlib.Path("data/raw").mkdir(parents=True, exist_ok=True)
df.to_csv("data/raw/banking77.csv", index=False)
EOF
```

Then run `make prepare-data` to produce the processed splits.

## Available Configs

Each strategy has a dedicated config file under `configs/`. All inherit shared defaults from `configs/base.yaml`.


| Config file               | Strategy           | Description                                                              |
| ------------------------- | ------------------ | ------------------------------------------------------------------------ |
| `frozen_encoder.yaml`     | Frozen encoder     | Only the classifier head is trained; encoder weights are fixed           |
| `full_finetune.yaml`      | Full fine-tuning   | All BERT weights are updated end-to-end                                  |
| `gradual_unfreezing.yaml` | Gradual unfreezing | Encoder layers are unfrozen progressively during training                |
| `lora.yaml`               | LoRA (PEFT)        | Parameter-efficient fine-tuning via low-rank adapters                    |
| `dapt_then_finetune.yaml` | DAPT + fine-tuning | Domain-adaptive MLM pretraining on Banking77 corpus, then classification |


Pass any of these as `CONFIG=configs/<config>.yaml` to the commands below.

## Common Commands

All commands are defined in the Makefile.


| Command                                                | Purpose                                   |
| ------------------------------------------------------ | ----------------------------------------- |
| `make prepare-data`                                    | Build train/val/test splits               |
| `make train CONFIG=configs/<config>.yaml`              | Train one strategy                        |
| `make evaluate CONFIG=configs/<config>.yaml`           | Evaluate model on test set                |
| `make analyze-errors CONFIG=configs/<config>.yaml`     | Generate error analysis                   |
| `make calibrate CONFIG=configs/<config>.yaml`          | Fit temperature scaling                   |
| `make robustness CONFIG=configs/<config>.yaml`         | Run robustness evaluation                 |
| `make predict CONFIG=configs/<config>.yaml TEXT="..."` | Run local prediction                      |
| `make serve CONFIG=configs/<config>.yaml`              | Start FastAPI service                     |
| `make suite`                                           | Run all experiment configs                |
| `make check`                                           | Run formatting, linting, typecheck, tests |


Run `make help` to see the full list of available commands.

## End-to-End Workflow

This runs the full pipeline for a single strategy: data → training → evaluation → calibration → robustness.

```bash
make prepare-data
make train CONFIG=configs/<config>.yaml
make evaluate CONFIG=configs/<config>.yaml
make analyze-errors CONFIG=configs/<config>.yaml
make calibrate CONFIG=configs/<config>.yaml
make robustness CONFIG=configs/<config>.yaml
```

Or run the whole sequence with one command:

```bash
make pipeline CONFIG=configs/<config>.yaml
```

## Full Benchmark

This is the main entrypoint for comparing all strategies under identical conditions.

Run all five strategies end-to-end and aggregate results into a single CSV:

```bash
make suite
```

Results are saved to `artifacts/reports/experiment_summary.csv`.

To skip the training or DAPT step (e.g. when checkpoints already exist):

```bash
make suite-skip-train
make suite-skip-dapt
```

## API Serving

The API exposes a production-style inference layer.

Start the FastAPI inference service:

```bash
make serve CONFIG=configs/<config>.yaml
```

Send a prediction request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I tried to make a payment but my card was declined."}'
```

Override host and port:

```bash
make serve CONFIG=configs/<config>.yaml HOST=127.0.0.1 PORT=9000
```

## Quality Checks

```bash
make check        # format-check + lint + typecheck + test (full CI gate)
make test         # pytest only
make lint         # ruff linter only
make typecheck    # mypy on transferlab/
make format       # auto-fix formatting with black and ruff
```

## Reproducibility

The project supports two installation modes:

Development:

```bash
make install
```

Strict reproduction:

```bash
make install-frozen
```

Notes:

- `requirements.txt` contains a fully pinned environment
- `pyproject.toml` defines direct dependencies
- all experiments are config-driven
- seeds are fixed across Python / NumPy / PyTorch

## Project Structure

```
BBC-news-classification-lab/
│
├── README.md                         # Project overview, quick start, architecture, and results
├── pyproject.toml                    # Package metadata, linting, formatting, and test configuration
├── requirements.txt                  # Pinned runtime and dev dependencies for reproducible environments
├── Makefile                          # Short-form commands for running pipelines and common operations
├── .env.example                      # Environment variable template for API keys and inference settings
├── .gitignore                        # Excludes data, model artifacts, caches, and build outputs
├── Dockerfile                        # Container image definition for serving and inference deployment
├── docker-compose.example.yml        # Example Compose file for running the inference API via Docker
│
├── transferlab/                      # Core modules (not a standalone library)
│   ├── __init__.py
│   ├── constants.py                  # Class labels, default paths, and file name constants
│   │
│   ├── data/
│   │   ├── loader.py                 # Reads CSV files into pandas DataFrames and HuggingFace Datasets
│   │   ├── preprocessing.py          # Text cleaning, deduplication, and label normalization
│   │   ├── splitting.py              # Stratified train/val/test splitting and low-resource sampling
│   │   ├── tokenization.py           # AutoTokenizer wrapper and batch tokenization utilities
│   │   └── robustness.py             # Typo injection, word dropout, and noise augmentation
│   │
│   ├── models/
│   │   ├── factory.py                # Builds AutoModelForSequenceClassification with correct num_labels
│   │   ├── freezing.py               # Freeze and unfreeze encoder layers for transfer learning strategies
│   │   └── lora.py                   # Applies PEFT LoRA config to a pretrained encoder
│   │
│   ├── training/
│   │   ├── trainer.py                # Thin wrapper around HuggingFace Trainer with project defaults
│   │   ├── strategies.py             # Applies frozen / full / gradual / LoRA training strategy to a model
│   │   └── seed.py                   # Sets random seeds across Python, NumPy, and PyTorch for reproducibility
│   │
│   ├── dapt/
│   │   └── mlm_trainer.py            # AutoModelForMaskedLM setup and MLM training loop for DAPT
│   │
│   ├── evaluation/
│   │   ├── metrics.py                # Accuracy, macro/weighted F1, and per-class precision/recall/F1
│   │   ├── evaluator.py              # Runs a model over a dataset and collects predictions and logits
│   │   ├── error_analysis.py         # Identifies high-confidence mistakes and per-class failure patterns
│   │   └── reports.py                # Serializes evaluation results to JSON and CSV artifacts
│   │
│   ├── calibration/
│   │   ├── temperature_scaling.py    # Learns a scalar temperature on validation logits to calibrate confidence
│   │   └── ece.py                    # Computes Expected Calibration Error over binned confidence intervals
│   │
│   ├── inference/
│   │   ├── predictor.py              # Loads model, tokenizer, and calibrator; exposes predict and predict_batch
│   │   └── abstention.py             # Applies confidence threshold to abstain from low-certainty predictions
│   │
│   ├── serving/
│   │   ├── api.py                    # FastAPI application with health, readiness, and prediction endpoints
│   │   └── schemas.py                # Pydantic request and response models enforcing the API contract
│   │
│   └── utils/
│       ├── io.py                     # Generic read/write helpers for JSON, CSV, and plain files
│       ├── logging.py                # Structured logging setup for consistent pipeline observability
│       └── device.py                 # Selects the appropriate compute device (cpu / cuda / mps)
│
├── configs/
│   ├── base.yaml                     # Shared defaults for data, model, training, evaluation, and serving
│   ├── frozen_encoder.yaml           # Config for frozen-encoder baseline (head-only training)
│   ├── full_finetune.yaml            # Config for full BERT fine-tuning (supervised baseline)
│   ├── gradual_unfreezing.yaml       # Config for layer-by-layer unfreezing schedule
│   ├── lora.yaml                     # Config for LoRA/PEFT parameter-efficient fine-tuning
│   └── dapt_then_finetune.yaml       # Config for domain-adaptive pretraining followed by classification
│
├── scripts/
│   ├── prepare_data.py               # Reads raw Banking77 CSV, cleans text, and produces stratified splits
│   ├── train.py                      # Trains a classifier for a given config and transfer learning strategy
│   ├── run_dapt.py                   # Runs continued MLM pretraining on Banking77 corpus for domain adaptation
│   ├── evaluate.py                   # Computes accuracy, F1, confusion matrix, and saves predictions
│   ├── calibrate.py                  # Fits temperature scaling on validation logits and reports ECE
│   ├── evaluate_robustness.py        # Generates noisy test sets and measures accuracy degradation
│   ├── analyze_errors.py             # Identifies high-confidence errors, confusion pairs, and weak classes
│   ├── predict.py                    # CLI tool for single-text or batch inference from a saved checkpoint
│   ├── serve.py                      # Launches the FastAPI inference service with a selected model
│   └── run_experiment_suite.py       # Runs all strategies end-to-end and aggregates results into summary.csv
│
├── data/
│   ├── raw/
│   │   └── banking77.csv              # Original Banking77 dataset with labels
│   ├── processed/
│   │   ├── train.csv                 # Cleaned and split training set
│   │   ├── val.csv                   # Validation set for hyperparameter tuning and early stopping
│   │   ├── test.csv                  # Held-out test set for final evaluation
│   │   └── label_mapping.json        # Stable label-to-index mapping used across all splits
│   └── robustness/
│       ├── test_typos.csv            # Test set with character-level noise and simulated typos
│       └── test_word_dropout.csv     # Test set with random word deletions
│
├── artifacts/                        # Generated outputs — not committed
│   ├── models/                       # Classification checkpoints saved after training
│   ├── dapt/                         # Domain-adapted encoder checkpoints from MLM pretraining
│   ├── calibrators/                  # Persisted temperature scaling parameters
│   └── reports/                      # Metrics, predictions, error analysis, and experiment summaries
│
├── tests/                            # Unit and integration tests covering all modules and scripts
│   ├── test_data_loader.py
│   ├── test_data_preprocessing.py
│   ├── test_data_splitting.py
│   ├── test_data_tokenization.py
│   ├── test_data_robustness.py
│   ├── test_models_loading.py
│   ├── test_models_freezing.py
│   ├── test_models_lora.py
│   ├── test_training_strategies.py
│   ├── test_dapt_mlm_trainer.py
│   ├── test_utils_io.py
│   ├── test_utils_device.py
│   ├── test_inference_predictor.py
│   ├── test_inference_abstention.py
│   ├── test_api.py
│   ├── test_train_script.py
│   ├── test_evaluate_script.py
│   ├── test_calibrate_script.py
│   ├── test_run_dapt_script.py
│   ├── test_evaluate_robustness_script.py
│   ├── test_prepare_data.py
│   └── test_run_experiment_suite.py
│
└── docs/
    ├── high-level project design-document.docx
    ├── PROJECT_STRUCTURE.md
    ├── step-by-step project implementation.docx
    └── technical tools and specifics.docx
```

## Architecture


| Layer           | Component                  | Details                                                                                                                                                                                                                |
| --------------- | -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Data**        | `transferlab/data/`        | Text cleaning, deduplication, label normalisation, stratified train/val/test split, stable label mapping; 5 noise transformations for robustness sets (character typos, word dropout, truncation, punctuation removal) |
| **Models**      | `transferlab/models/`      | DistilBERT via `AutoModelForSequenceClassification`; per-layer encoder freezing/unfreezing; LoRA low-rank adapter injection via PEFT                                                                                   |
| **Training**    | `transferlab/training/`    | Thin HuggingFace `Trainer` wrapper; strategy application (frozen / full / gradual unfreezing / LoRA); fixed-seed training; saves model, tokenizer, label mapping, config, and strategy summary                         |
| **DAPT**        | `transferlab/dapt/`        | Continued MLM pretraining via `AutoModelForMaskedLM` on Banking77 corpus (15% random masking); saves domain-adapted encoder checkpoint for downstream fine-tuning                                                      |
| **Evaluation**  | `transferlab/evaluation/`  | Accuracy, balanced accuracy, macro/weighted F1, per-class precision/recall; sklearn classification report; `predictions.csv` with per-sample confidence scores                                                         |
| **Calibration** | `transferlab/calibration/` | Temperature scalar fitted on validation logits via NLL minimisation; ECE and MCE computed over binned confidence intervals before and after scaling                                                                    |
| **Inference**   | `transferlab/inference/`   | `Predictor` loads model + tokenizer + calibrator; single-text and batch modes; confidence-based abstention with configurable threshold; automatic device selection (cpu / cuda / mps)                                  |
| **Serving**     | `transferlab/serving/`     | FastAPI app with `/predict`, `/health`, `/readiness` endpoints; Pydantic request/response schemas; all ML logic delegated to `Predictor`; launched via uvicorn                                                         |


## Deployment (Docker)

The Docker image is intended for **inference/serving only**. Training is performed outside Docker. Artifacts and data are mounted as read-only volumes at runtime — they are never baked into the image.

Before starting the container, ensure:

- a trained model is present in `artifacts/models/`
- a calibrator is present in `artifacts/calibrators/` (if temperature scaling is enabled in the config)
- the selected config points to the correct artifact paths

### Build image

```bash
make docker-build
```

### Run container

```bash
make docker-run
```

Mounts `./artifacts` and `./data` from the host as read-only volumes inside the container.

### Or via docker-compose

```bash
make docker-compose-up
```

Stop with:

```bash
make docker-compose-down
```

### Health check

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

### Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The team won the championship after a dramatic match."}'
```

### Notes

- The container expects `artifacts/` and `data/` to be present on the host and mounted via volumes.
- If `/ready` returns `not_ready`, check that the model path in the config matches the mounted volume structure.
- To use a different config, override the command in `docker-compose.example.yml` or pass it directly to `docker run`.

## Notes

- `artifacts/` is not committed
- datasets are generated via `make prepare-data`
- environment is reproducible via `requirements.txt`

