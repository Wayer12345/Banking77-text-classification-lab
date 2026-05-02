# TransferLab — BBC News Classification

A production-grade NLP system for multi-class news article classification using BERT-based transfer learning strategies.

## Overview

This project benchmarks multiple transfer learning approaches on the [BBC News dataset](https://www.kaggle.com/datasets/shivamkushwaha/bbc-full-text-document-classification) (5 categories: business, entertainment, politics, sport, tech).

| Strategy | Description |
|---|---|
| `frozen_encoder` | Classifier head only, encoder frozen |
| `full_finetune` | Full BERT fine-tuning |
| `gradual_unfreezing` | Progressive layer unfreezing during training |
| `lora` | Parameter-efficient fine-tuning via LoRA/PEFT |
| `dapt_then_finetune` | Domain-adaptive pretraining → classification |

## Setup

```bash
# Clone the repo
git clone <repo-url> && cd BBC-news-classification-lab

# Create and activate venv
python -m venv .venv
source .venv/bin/activate

# Install all dependencies
make install
```

For a strictly reproducible environment from the pinned `requirements.txt`:

```bash
make install-frozen
```

## Common Commands

| Command | Purpose |
|---|---|
| `make prepare-data` | Build train/val/test splits |
| `make train CONFIG=configs/full_finetune.yaml` | Train one strategy |
| `make evaluate CONFIG=configs/full_finetune.yaml` | Evaluate model on test set |
| `make analyze-errors CONFIG=configs/full_finetune.yaml` | Generate error analysis |
| `make calibrate CONFIG=configs/full_finetune.yaml` | Fit temperature scaling |
| `make robustness CONFIG=configs/full_finetune.yaml` | Run robustness evaluation |
| `make predict CONFIG=configs/full_finetune.yaml TEXT="..."` | Run local prediction |
| `make serve CONFIG=configs/full_finetune.yaml` | Start FastAPI service |
| `make suite` | Run all experiment configs |
| `make check` | Run formatting, linting, typecheck, tests |

Run `make help` to see the full list of available commands.

## End-to-End Workflow

Train, evaluate, and analyse a single strategy from scratch:

```bash
make prepare-data
make train CONFIG=configs/full_finetune.yaml
make evaluate CONFIG=configs/full_finetune.yaml
make analyze-errors CONFIG=configs/full_finetune.yaml
make calibrate CONFIG=configs/full_finetune.yaml
make robustness CONFIG=configs/full_finetune.yaml
```

Or run the whole sequence with one command:

```bash
make pipeline CONFIG=configs/full_finetune.yaml
```

## Full Benchmark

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

Start the FastAPI inference service:

```bash
make serve CONFIG=configs/full_finetune.yaml
```

Send a prediction request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The team won the championship after a dramatic match."}'
```

Override host and port:

```bash
make serve CONFIG=configs/full_finetune.yaml HOST=127.0.0.1 PORT=9000
```

## Quality Checks

```bash
make check        # format-check + lint + typecheck + test (full CI gate)
make test         # pytest only
make lint         # ruff linter only
make typecheck    # mypy on transferlab/
make format       # auto-fix formatting with black and ruff
```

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
│
├── transferlab/                      # Core library — importable as `from transferlab.xxx import ...`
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
│   ├── prepare_data.py               # Reads raw BBC CSV, cleans text, and produces stratified splits
│   ├── train.py                      # Trains a classifier for a given config and transfer learning strategy
│   ├── run_dapt.py                   # Runs continued MLM pretraining on BBC corpus for domain adaptation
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
│   │   └── banking77.csv              # Original BBC News dataset with labels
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
├── tests/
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

| Layer | Component | Details |
|---|---|---|
| **Data** | `transferlab/data/` | Stratified splits, robustness sets (typos, word-dropout) |
| **Models** | `transferlab/models/` | `AutoModelForSequenceClassification` via HuggingFace Transformers |
| **Training** | `transferlab/training/` | HuggingFace `Trainer` with frozen / full / gradual / LoRA strategies |
| **DAPT** | `transferlab/dapt/` | Continued MLM pretraining on BBC corpus before classification |
| **Evaluation** | `transferlab/evaluation/` | Accuracy, macro F1, confusion matrix, per-class error analysis |
| **Calibration** | `transferlab/calibration/` | Temperature scaling + Expected Calibration Error (ECE) |
| **Inference** | `transferlab/inference/` | Single-text / batch prediction with confidence-based abstention |
| **Serving** | `transferlab/serving/` | FastAPI REST API with health, readiness, and predict endpoints |

## Notes

- `artifacts/` is not committed to git. All model checkpoints, reports, and calibrators are generated locally.
- `data/processed/` and `data/robustness/` are generated by `make prepare-data` and `make robustness` respectively.
- `requirements.txt` contains the pinned frozen environment for exact reproducibility.
- `pyproject.toml` contains project metadata and direct (unpinned) dependencies used for development installs.
