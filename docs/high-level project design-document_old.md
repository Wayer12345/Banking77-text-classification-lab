# 📘 TransferLab — High-Level Design Document

Production-Grade NLP System for Banking Intent Classification with Transfer Learning

---

## 1. 🎯 Objectives

### 1.1 Goal

Build an end-to-end NLP system that:

- compares multiple transfer learning strategies under identical conditions
- produces reproducible and interpretable results
- simulates real-world production constraints

This is not just a model — it is a full ML system.

### 1.2 What the system demonstrates

- Transfer learning trade-offs (quality vs efficiency)
- Model calibration and uncertainty handling
- Robustness under noisy real-world inputs
- Production-style inference (CLI + FastAPI)
- Reproducible ML pipeline (config-driven, fixed seeds, artifact-based)

### 1.3 Requirements

**Functional**

- Train models using multiple transfer learning strategies
- Evaluate and compare results across strategies
- Perform calibration and robustness evaluation
- Serve predictions via REST API

**Non-functional**

- Reproducibility (fixed seeds, config-driven)
- Modularity (easy to extend with new strategies)
- Separation of concerns (data / model / training / inference / serving layers)
- CPU-first (GPU/MPS optional via automatic device selection)
- Minimal hidden state (all outputs as saved artifacts)

---

## 2. 📊 Data Layer

### 2.1 Dataset

Banking77 dataset (`PolyAI/banking77` on Hugging Face):

- ~13,100 samples (banking customer service queries)
- 77 fine-grained intent classes
- Domain: retail banking (card management, account operations, transactions, travel notifications, etc.)

### 2.2 Pipeline

```
raw CSV
→ cleaning
→ label normalization
→ stratified train/val/test split
→ tokenization
```

### 2.3 Preprocessing

- text normalization (whitespace, casing)
- duplicate removal
- label standardization and validation
- validation of required columns

### 2.4 Splitting

- stratified split (preserves class distribution)
- fixed seed (reproducible across runs)
- default ratios:
  - train: 70%
  - val:   15%
  - test:  15%
- stable label-to-index mapping saved as `label_mapping.json`

### 2.5 Tokenization

- HuggingFace `AutoTokenizer` (aligned with base model)
- `max_length = 512` (DistilBERT limit; Banking77 queries are typically short)
- truncation enabled
- dynamic padding (`DataCollatorWithPadding`)

---

## 3. 🧠 Model Layer

### 3.1 Base Model

**DistilBERT** (`distilbert-base-uncased`)

- Faster and lighter than full BERT (40% fewer parameters)
- Good latency/quality trade-off for classification tasks

### 3.2 Architecture

```
[CLS token representation]
→ classification head (linear, 77 outputs)
→ logits
```

### 3.3 Output

```
logits → softmax → probabilities
```

Probabilities used for:

- prediction (argmax)
- calibration (temperature scaling)
- abstention (confidence thresholding)

---

## 4. 🔁 Transfer Learning Strategies

All 5 strategies operate on the same DistilBERT base model and Banking77 dataset.

### 4.1 Frozen Encoder

- encoder frozen; only the classification head is trained
- **Pros:** fast training; low overfitting risk
- **Cons:** limited adaptation to Banking77 vocabulary

### 4.2 Full Fine-Tuning

- all DistilBERT parameters updated end-to-end
- **Pros:** highest accuracy potential
- **Cons:** computationally expensive; risk of overfitting on small data

### 4.3 Gradual Unfreezing

- encoder layers are progressively unfrozen during training
- **Purpose:**
  - stabilize fine-tuning by starting with the head only
  - reduce catastrophic forgetting of pretrained representations

### 4.4 LoRA (PEFT)

- injects low-rank adapter matrices into attention layers (Q, V projections)
- base model weights remain frozen
- **Pros:** very parameter-efficient; low memory footprint (~1.2% trainable parameters)

### 4.5 DAPT (Domain-Adaptive Pretraining)

**Pipeline:**

```
Banking77 raw text
→ continued MLM pretraining (15% random token masking)
→ domain-adapted encoder checkpoint
→ standard classification fine-tuning
```

**Purpose:**

- adapt model vocabulary and representations to banking domain
- improve downstream classification accuracy (especially robustness)

---

## 5. 🏋️ Training Pipeline

### 5.1 Flow

```
processed dataset
→ tokenization
→ model loaded via AutoModelForSequenceClassification
→ strategy applied (freeze / LoRA / unfreezing schedule)
→ HuggingFace Trainer
→ artifacts saved (model, tokenizer, label mapping, config, strategy summary)
```

### 5.2 Trainer

Thin wrapper around HuggingFace `Trainer` with project-wide defaults:

- training loop with validation
- structured logging
- checkpointing

### 5.3 Loss

`CrossEntropyLoss` (standard for multi-class classification)

### 5.4 Optimization

- AdamW optimizer
- linear warmup + weight decay schedule

### 5.5 Reproducibility

Fixed seeds set across:

- Python (`random`)
- NumPy
- PyTorch (including CUDA)

---

## 6. 📏 Evaluation

### 6.1 Metrics

- accuracy
- macro F1 (primary metric — unweighted across 77 classes)
- weighted F1
- per-class precision / recall / F1
- balanced accuracy

### 6.2 Outputs (saved artifacts)

- `metrics.json`
- `predictions.csv` (with per-sample label, predicted label, and confidence score)
- sklearn classification report

### 6.3 Error Analysis

- high-confidence misclassifications
- low-confidence correct predictions
- per-class failure summary
- confusion pairs (most common prediction mistakes)
- worst-performing classes

---

## 7. 📉 Calibration

### 7.1 Problem

Model probabilities are often overconfident — the max-softmax score does not reliably reflect true class probability.

### 7.2 Solution: Temperature Scaling

- logits are divided by a scalar temperature T: `logits / T`
- T is learned on the validation set via NLL minimisation
- does not change the predicted class — only the probability distribution

### 7.3 Metrics

- **ECE** (Expected Calibration Error) — weighted average deviation across confidence bins
- **MCE** (Maximum Calibration Error) — worst-case bin deviation
- both reported before and after temperature scaling

### 7.4 Usage

- calibrated probabilities are loaded by the `Predictor` at inference time
- temperature scalar is persisted as a calibrator artifact

---

## 8. 🧪 Robustness Evaluation

### 8.1 Noise Types (5 transformations)

- character typos (simulated keyboard errors)
- word dropout (random word deletion)
- truncation (text cut to partial length)
- punctuation removal
- clean baseline (no modification — reference condition)

### 8.2 Evaluation Metrics

- per-noise: accuracy, coverage, macro F1
- absolute accuracy drop vs. clean baseline
- results aggregated into `experiment_summary.csv`

### 8.3 Purpose

- simulate real-world noisy user inputs (typos, incomplete messages)
- measure model stability and sensitivity to input quality

---

## 9. 🔍 Error Analysis

### 9.1 Goals

- identify systematic errors and model weaknesses
- understand which intents are confused with each other

### 9.2 Outputs

- worst-performing classes (by F1)
- high-confidence misclassifications (model is wrong and certain)
- low-confidence correct predictions (model is right but uncertain)
- confusion patterns (most frequent error pairs)
- per-class failure summary
- representative failure examples per intent

---

## 10. 🌐 Inference Layer

### 10.1 Pipeline

```
text input
→ tokenizer
→ model
→ logits
→ temperature scaling (optional, if calibrator present)
→ probabilities
→ abstention check
→ predicted intent + confidence score
```

### 10.2 Predictor

Encapsulates:

- model and tokenizer loading
- optional calibrator loading
- single-text inference (`predict`)
- batch inference (`predict_batch`)
- automatic device selection (cpu / cuda / mps)

### 10.3 CLI Support

- `predict.py` script: single-text or file-based batch prediction
- JSON/JSONL output format
- optional device override flag

---

## 11. 🚫 Abstention

### 11.1 Logic

```python
if max_confidence < threshold:
    abstain  # return no prediction
```

### 11.2 Configuration

- threshold is configurable per config file
- abstention is optional — disabled when `threshold = 0`

### 11.3 Purpose

- avoid propagating low-confidence predictions in production
- improve reliability and trustworthiness of the inference layer

---

## 12. 🌐 API Layer

### 12.1 Framework

FastAPI — launched via uvicorn

### 12.2 Endpoints

| Method | Path        | Description                                           |
| ------ | ----------- | ----------------------------------------------------- |
| `POST` | `/predict`  | Returns predicted intent label, confidence, calibration flag |
| `GET`  | `/health`   | Basic liveness check (always returns 200)             |
| `GET`  | `/readiness`| Model readiness check (returns `not_ready` until model is loaded) |

### 12.3 Features

- Pydantic-validated request and response schemas
- model readiness check before accepting traffic
- all ML logic delegated to the `Predictor` (no logic in route handlers)
- production-style separation of serving and inference layers

---

## 13. 📁 Experiments

### 13.1 Experiment Suite

Orchestrates all 5 strategies end-to-end in the correct order:

```
DAPT (if applicable) → train → evaluate → error analysis → calibrate → robustness
```

### 13.2 Output

```
artifacts/reports/experiment_summary.csv
```

Contains all metrics aggregated across strategies for direct comparison.

### 13.3 Purpose

- direct comparison of all strategies under identical conditions
- unified evaluation (same dataset, splits, seeds, evaluation protocol)

---

## 14. 🧪 Testing

- unit tests (all modules: data, models, training, evaluation, calibration, inference, utils)
- integration tests (scripts: train, evaluate, calibrate, robustness, DAPT, experiment suite)
- API tests (FastAPI endpoints via `TestClient`)
- training tests are smoke tests on tiny subsets (fast, not full training runs)

---

## 15. 🐳 Deployment

### 15.1 Docker

- containerised inference API — training is performed outside Docker
- artifacts and data are mounted as read-only volumes at runtime
- artifacts are never baked into the image

### 15.2 Prerequisites

- trained model checkpoint must exist in `artifacts/models/`
- calibrator must exist in `artifacts/calibrators/` (if enabled in config)
- config must point to the correct artifact paths

### 15.3 Commands

```bash
make docker-build          # build the container image
make docker-run            # run the inference container
make docker-compose-up     # start via docker-compose
make docker-compose-down   # stop via docker-compose
```

---

## 16. 📈 Summary

### 16.1 What the system provides

- 5 transfer learning strategies benchmarked on Banking77 (77-class intent classification)
- reproducible experiments (fixed seeds, config-driven, artifact persistence)
- calibrated predictions (temperature scaling + ECE/MCE reporting)
- robustness evaluation across 5 noise types
- error analysis (confidence profiles, confusion patterns, per-class diagnostics)
- production-ready inference layer (CLI + FastAPI + Docker)

### 16.2 Results snapshot

| Metric                  | full_finetune | frozen_encoder | gradual_unfreezing | lora  | dapt_finetune |
| ----------------------- | ------------- | -------------- | ------------------ | ----- | ------------- |
| `trainable_ratio`       | 1.000         | 0.010          | 0.221              | 0.012 | 1.000         |
| `accuracy`              | 0.866         | 0.092          | 0.761              | 0.687 | 0.875         |
| `f1_macro`              | 0.851         | 0.044          | 0.726              | 0.656 | 0.863         |
| `ece_before`            | 0.345         | 0.180          | 0.391              | 0.424 | 0.524         |
| `ece_after`             | 0.018         | 0.069          | 0.030              | 0.025 | 0.014         |
| `typos_accuracy`        | 0.286         | 0.000          | 0.043              | 0.348 | 0.641         |
| `word_dropout_accuracy` | 0.454         | 0.000          | 0.088              | 0.506 | 0.763         |
