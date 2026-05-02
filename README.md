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

## Quick Start

```bash
# Clone the repo
git clone <repo-url> && cd BBC-news-classification-lab

# Create venv
python3.12 -m venv .venv
source .venv/bin/activate

# Reproducible frozen environment (recommended)
pip install -r requirements.txt
pip install -e .

# Or install directly from pyproject.toml (resolves deps fresh)
# pip install -e ".[dev]"

# Prepare data (after activating venv)
make prepare

# Train a model (e.g. full fine-tune)
make train CFG=configs/full_finetune.yaml

# Evaluate
make evaluate CFG=configs/full_finetune.yaml

# Serve
make serve CFG=configs/full_finetune.yaml
```

## Results

Results and reports are stored in `artifacts/reports/` after running experiments.

Run the full experiment suite:

```bash
make suite
```

## Project Structure

```
BBC-news-classification-lab/
│
├── README.md                         # Project overview, quick start, architecture, and results
├── pyproject.toml                    # Package metadata, linting, formatting, and test configuration
├── requirements.txt                  # Pinned runtime and dev dependencies for reproducible environments
├── .env.example                      # Environment variable template for API keys and inference settings
├── .gitignore                        # Excludes data, model artifacts, caches, and build outputs
├── Dockerfile                        # Container image definition for serving and inference deployment
├── Makefile                          # Short-form commands for running pipelines and common operations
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
├── artifacts/
│   ├── models/                       # Classification checkpoints saved after training
│   ├── dapt/                         # Domain-adapted encoder checkpoints from MLM pretraining
│   ├── calibrators/                  # Persisted temperature scaling parameters
│   └── reports/                      # Metrics, predictions, error analysis, and experiment summaries
│
├── tests/
│   ├── test_data.py                  # Covers loader, preprocessing, splitting, and label mapping correctness
│   ├── test_training_smoke.py        # Short training run on a tiny subset to verify the pipeline is not broken
│   ├── test_metrics.py               # Validates metric computation against known ground-truth inputs
│   ├── test_calibration.py           # Ensures temperature scaling and ECE calculation behave correctly
│   ├── test_inference.py             # Checks predictor output schema, probability sums, and abstention logic
│   └── test_api.py                   # Tests health, readiness, and predict endpoints via TestClient
│
└── docs/
    ├── high-level project design-document.docx      # High-level architecture and design decisions
    ├── PROJECT_STRUCTURE.md                          # Annotated directory tree
    ├── step-by-step project implementation.docx     # Incremental implementation guide
    └── technical tools and specifics.docx           # Frameworks, libraries, and implementation rationale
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
