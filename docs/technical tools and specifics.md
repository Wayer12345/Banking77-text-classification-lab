# Technical Tools and Specifics

Transfer Learning Benchmarking & Serving Framework for Banking Intent Classification

---

## 1. Core ML stack

### Язык

**Python 3.12+**

Почему:

- стандарт для ML/NLP
- совместимость с PyTorch, Hugging Face, FastAPI
- удобно для production API

---

### Deep Learning Framework

**PyTorch**

Используем для:

- training loop
- loss-функций
- freezing/unfreezing слоёв
- gradient clipping

PyTorch — основной backend для Hugging Face Transformers.

---

### Transformer Models

**Hugging Face Transformers**

Используем:

- `AutoTokenizer`
- `AutoModelForSequenceClassification`
- `AutoModelForMaskedLM`
- `Trainer`
- `TrainingArguments`
- `DataCollatorWithPadding`
- `DataCollatorForLanguageModeling`

`Trainer` — готовый training/evaluation loop для Transformer-моделей, поддерживает batching, padding, distributed training и mixed precision.

---

## 2. Базовые модели

### Основная модель

**`distilbert-base-uncased`**

Почему:

- на 40% меньше параметров, чем полный BERT
- хороший баланс latency/quality для classification tasks
- быстрее обучается на CPU/MPS

---

### Дополнительные модели (для ablation)

```
bert-base-uncased
roberta-base
```

---

## 3. Transfer learning технологии

### 3.1 Frozen Encoder

Технологии:

```
PyTorch requires_grad=False
Transformers AutoModelForSequenceClassification
```

Реализация:

```python
for param in model.distilbert.parameters():
    param.requires_grad = False
```

Используется как быстрый baseline.

---

### 3.2 Full Fine-Tuning

Технологии:

```
Transformers Trainer
AdamW
linear warmup scheduler
```

Обучаются все параметры encoder + classification head.

---

### 3.3 Gradual Unfreezing

Технологии:

```
PyTorch parameter groups
custom TrainerCallback
```

Логика:

```
epoch 1 → train head only
epoch 2 → unfreeze last 1 DistilBERT layer
epoch 3 → unfreeze last 3 DistilBERT layers
epoch 4 → unfreeze all layers
```

---

### 3.4 LoRA / PEFT

Технологии:

```
Hugging Face PEFT
LoRA
```

LoRA — PEFT-метод, который добавляет low-rank матрицы и обучает малое число дополнительных параметров вместо полного обновления модели. Это снижает стоимость fine-tuning и хранения моделей.

Используем:

```python
from peft import LoraConfig, get_peft_model
```

Цели LoRA:

```
query
value
```

Trainable ratio: ~1.2% от всех параметров.

---

### 3.5 DAPT — Domain-Adaptive Pretraining

Технологии:

```
AutoModelForMaskedLM
DataCollatorForLanguageModeling
Trainer
```

Pipeline:

```
Banking77 raw texts
  ↓
masked language modeling (15% random masking)
  ↓
domain-adapted DistilBERT checkpoint
  ↓
sequence classification fine-tuning
```

Это технически называется: **Continued Pretraining / Domain-Adaptive Pretraining**

---

## 4. Data stack

### Dataset loading

```
pandas
datasets (Hugging Face)
scikit-learn
```

Используем:

```python
pandas.read_csv()
datasets.Dataset.from_pandas()
train_test_split(stratify=...)
```

Датасет: `PolyAI/banking77` — ~13,100 banking customer service queries, 77 intent classes.

---

### Data validation

```
pydantic
```

Проверяем:

- есть ли `text`
- есть ли `label`
- нет ли пустых текстов
- labels входят в допустимый список (77 классов)
- нет ли дубликатов

---

### Tokenization

**Hugging Face `AutoTokenizer`**

Настройки:

```
max_length = 512
truncation = true
padding = dynamic
```

Для обучения лучше dynamic padding через:

```python
DataCollatorWithPadding
```

---

## 5. Training stack

### Основной вариант

**Hugging Face Trainer**

Почему:

- быстро реализовать несколько стратегий
- встроенный eval loop
- logging
- checkpointing
- distributed training support

---

## 6. Configs

**Plain YAML + custom config loader**

Структура конфигов:

```
configs/
  base.yaml                  # shared defaults
  frozen_encoder.yaml
  full_finetune.yaml
  gradual_unfreezing.yaml
  lora.yaml
  dapt_then_finetune.yaml
```

Загрузка:

```python
from transferlab.utils.config import load_config

cfg = load_config("configs/full_finetune.yaml")
```

Передача конфига:

```bash
make train CONFIG=configs/full_finetune.yaml
make evaluate CONFIG=configs/lora.yaml
```

---

## 7. Evaluation stack

### Метрики

```
scikit-learn
numpy
pandas
```

Считаем:

- accuracy
- macro F1 (primary — unweighted across 77 classes)
- weighted F1
- balanced accuracy
- per-class precision/recall/F1

---

### Calibration

```
PyTorch
scikit-learn
```

Реализуем:

- temperature scaling
- Expected Calibration Error (ECE)
- Maximum Calibration Error (MCE)

Артефакты:

```
artifacts/calibrators/<model_name>/temperature.json
artifacts/reports/<run_name>/calibration_metrics.json
```

---

### Error analysis

```
pandas
scikit-learn
```

Генерируем:

```
artifacts/reports/<run_name>/error_analysis.json
artifacts/reports/<run_name>/high_confidence_errors.csv
artifacts/reports/<run_name>/predictions.csv
```

---

## 8. Robustness stack

### Noise generation

Custom Python augmentations (без внешних зависимостей):

```
char deletion
char swap
random typo
word dropout
punctuation removal
truncation
```

Почему кастомно:

- меньше зависимостей
- прозрачнее
- легче объяснить

---

### Robust evaluation

Custom eval runner.

Noise-сценарии:

```
clean          (baseline)
typos
word_dropout
truncation
punctuation_removal
```

Сохраняется:

```
artifacts/reports/<run_name>/robustness.json
```

---

## 9. Serving stack

### API framework

```
FastAPI
Uvicorn
Pydantic
```

FastAPI — современный high-performance framework для Python API на type hints.

Endpoints:

```
POST /predict
GET  /health
GET  /readiness
```

---

### Inference

```
PyTorch torch.inference_mode()
Transformers AutoTokenizer
Transformers AutoModelForSequenceClassification
```

Оптимизации:

```python
model.eval()
torch.inference_mode()
dynamic padding
```

---

### Response schema

```python
class PredictionResponse(BaseModel):
    label: str
    confidence: float
    abstained: bool
```

---

## 10. Model packaging

### Artifacts

```
artifacts/models/<strategy>/
  config.json
  tokenizer/
  model.safetensors
  label_mapping.json
  strategy_summary.json
```

### Serialization

```
Hugging Face save_pretrained
safetensors
```

Используем:

```python
model.save_pretrained(path)
tokenizer.save_pretrained(path)
```

---

## 11. CLI stack

**argparse** (встроенный Python)

Скрипты:

```bash
python scripts/prepare_data.py
python scripts/train.py --config configs/full_finetune.yaml
python scripts/run_dapt.py --config configs/dapt_then_finetune.yaml
python scripts/evaluate.py --config configs/full_finetune.yaml
python scripts/serve.py --config configs/full_finetune.yaml
python scripts/predict.py --config configs/full_finetune.yaml --text "..."
python scripts/run_experiment_suite.py
```

Или через `Makefile`:

```bash
make train CONFIG=configs/full_finetune.yaml
make serve CONFIG=configs/full_finetune.yaml TEXT="..."
make suite
```

---

## 12. Testing stack

```
pytest
pytest-cov
httpx
```

Тестируем:

- data loading
- label mapping
- tokenization
- model forward pass
- training smoke test (на tiny subset)
- metrics
- calibration
- API endpoints

Для FastAPI:

```python
from fastapi.testclient import TestClient
```

---

## 13. Code quality stack

```
ruff     — linter
black    — formatter
mypy     — type checker
```

Команды:

```bash
make check          # format-check + lint + typecheck + test
make lint           # ruff linter only
make typecheck      # mypy on transferlab/
make format         # auto-fix formatting
```

---

## 14. Deployment stack

```
Docker
Docker Compose
```

Dockerfile:

- Python slim
- установка зависимостей
- копирование `src`, `scripts`, `configs`
- запуск uvicorn
- artifacts и data монтируются как read-only volumes (не копируются в образ)

---

## 15. CI/CD

**GitHub Actions**

Pipeline:

```
lint
type-check
unit tests
API smoke test
Docker build
```

---

## 16. Итоговый стек проекта

| Layer       | Tool / Library                    |
| ----------- | --------------------------------- |
| Language    | Python 3.12+                      |
| DL Framework| PyTorch                           |
| NLP Models  | Hugging Face Transformers         |
| PEFT        | Hugging Face PEFT / LoRA          |
| Training    | HuggingFace Trainer               |
| Configs     | Plain YAML + custom config loader |
| Metrics     | scikit-learn + numpy + pandas     |
| API         | FastAPI + Uvicorn + Pydantic      |
| CLI         | argparse (scripts)                |
| Testing     | pytest + httpx                    |
| Quality     | ruff + black + mypy               |
| Packaging   | Docker + docker-compose           |
