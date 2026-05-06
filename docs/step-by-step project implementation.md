# Пошаговый алгоритм реализации

---

## 0. Создать каркас проекта

```bash
mkdir Banking77-text-classification-lab
cd Banking77-text-classification-lab
```

Создать структуру:

```
configs/
data/raw/
data/processed/
data/robustness/
artifacts/models/
artifacts/dapt/
artifacts/calibrators/
artifacts/reports/
scripts/
src/transferlab/
tests/
docs/
```

Сразу добавить:

```
README.md
pyproject.toml
requirements.txt
.env.example
.gitignore
Dockerfile
docker-compose.example.yml
Makefile
```

---

## 1. Настроить зависимости

Минимальный стек:

```
torch
transformers
datasets
peft
scikit-learn
pandas
numpy
pydantic
pyyaml
fastapi
uvicorn
pytest
```

Дополнительно:

```
matplotlib
tqdm
```

Установка:

```bash
python -m venv .venv
source .venv/bin/activate
make install
```

---

## 2. Реализовать конфигурацию

Файлы:

```
src/transferlab/utils/config.py
```

Что должно быть:

```python
load_config(path: str) -> dict
```

Конфиги:

```
configs/base.yaml
configs/frozen_encoder.yaml
configs/full_finetune.yaml
configs/gradual_unfreezing.yaml
configs/lora.yaml
configs/dapt_then_finetune.yaml
```

В конфиге должны быть:

```yaml
data:
  raw_path: data/raw/banking77.csv
  train_path: data/processed/train.csv
  val_path: data/processed/val.csv
  test_path: data/processed/test.csv

model:
  name: distilbert-base-uncased
  max_length: 512

training:
  batch_size: 16
  epochs: 3
  learning_rate: 2e-5
  seed: 42

strategy:
  name: full_finetune

output:
  model_dir: artifacts/models/full_finetune
```

---

## 3. Подготовить данные

Файлы:

```
src/transferlab/data/loader.py
src/transferlab/data/preprocessing.py
src/transferlab/data/splitting.py
scripts/prepare_data.py
```

### 3.1 Loader

Загружает `banking77.csv`.

Ожидаемые колонки:

```
text
label
```

Скачать датасет:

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

### 3.2 Preprocessing

Минимально:

- удалить пустые тексты
- удалить дубликаты
- нормализовать пробелы
- привести label к int id (77 классов Banking77)

### 3.3 Splitting

Сделать stratified split:

```
train: 70%
val:   15%
test:  15%
```

Сохранить:

```
data/processed/train.csv
data/processed/val.csv
data/processed/test.csv
data/processed/label_mapping.json
```

Команда:

```bash
make prepare-data
```

---

## 4. Реализовать tokenization

Файл:

```
src/transferlab/data/tokenization.py
```

Функции:

```python
build_tokenizer(model_name: str)
tokenize_dataset(dataset, tokenizer, max_length: int)
```

Использовать:

```python
AutoTokenizer.from_pretrained(...)
```

Настройки:

```python
truncation=True
padding=False
max_length=512
```

Padding делать через `DataCollatorWithPadding`.

---

## 5. Реализовать model factory

Файлы:

```
src/transferlab/models/factory.py
src/transferlab/models/freezing.py
src/transferlab/models/lora.py
```

### 5.1 Factory

```python
build_sequence_classifier(
    model_name: str,
    num_labels: int  # 77 для Banking77
)
```

Через:

```python
AutoModelForSequenceClassification.from_pretrained(...)
```

### 5.2 Freezing

Функции:

```python
freeze_encoder(model)
unfreeze_encoder(model)
unfreeze_last_n_layers(model, n: int)
```

### 5.3 LoRA

Функция:

```python
apply_lora(model, r, alpha, dropout)
```

Через `peft`.

---

## 6. Реализовать базовый training pipeline

Файлы:

```
src/transferlab/training/trainer.py
scripts/train.py
```

Использовать `transformers.Trainer`.

Что сделать:

- загрузить config
- загрузить train/val из `data/processed/`
- построить tokenizer
- токенизировать данные
- построить модель (DistilBERT, 77 классов)
- применить strategy
- обучить
- сохранить модель
- сохранить tokenizer
- сохранить metrics

Скрипт:

```bash
make train CONFIG=configs/full_finetune.yaml
```

---

## 7. Реализовать стратегии обучения

Файл:

```
src/transferlab/training/strategies.py
```

### 7.1 Frozen Encoder

```
strategy.name = frozen_encoder
```

Действие:

```python
freeze_encoder(model)
```

### 7.2 Full Fine-Tuning

```
strategy.name = full_finetune
```

Действие: ничего не замораживать.

### 7.3 Gradual Unfreezing

Реализовать после baseline.

Логика:

```
epoch 1: train head only
epoch 2: unfreeze last 1 layer
epoch 3: unfreeze last 3 layers
epoch 4: unfreeze all
```

Через кастомный `TrainerCallback`.

### 7.4 LoRA

```
strategy.name = lora
```

Действие:

```python
apply_lora(model)
```

Проверить и вывести:

```
trainable parameters / total parameters
```

---

## 8. Реализовать evaluation

Файлы:

```
src/transferlab/evaluation/metrics.py
src/transferlab/evaluation/evaluator.py
src/transferlab/evaluation/reports.py
scripts/evaluate.py
```

Метрики:

```
accuracy
macro_f1
weighted_f1
per_class precision/recall/F1
balanced accuracy
```

Сохранять:

```
artifacts/reports/<run_name>/metrics.json
artifacts/reports/<run_name>/classification_report.json
artifacts/reports/<run_name>/predictions.csv
```

Команда:

```bash
make evaluate CONFIG=configs/full_finetune.yaml
```

---

## 9. Реализовать error analysis

Файл:

```
src/transferlab/evaluation/error_analysis.py
```

Что считать:

- top confusion pairs
- high-confidence wrong examples
- low-confidence correct examples
- самые проблемные классы (by F1)
- per-class failure summary

Сохранять:

```
artifacts/reports/<run_name>/error_analysis.json
artifacts/reports/<run_name>/high_confidence_errors.csv
```

Команда:

```bash
make analyze-errors CONFIG=configs/full_finetune.yaml
```

---

## 10. Реализовать calibration

Файлы:

```
src/transferlab/calibration/temperature_scaling.py
src/transferlab/calibration/ece.py
scripts/calibrate.py
```

### 10.1 Temperature scaling

На validation set найти температуру T.

```
logits_calibrated = logits / T
```

Оптимизировать NLL.

Сохранить:

```
artifacts/calibrators/<model_name>/temperature.json
```

### 10.2 ECE

Считать:

```
ECE до calibration
ECE после calibration
MCE до calibration
MCE после calibration
```

Сохранить:

```
artifacts/reports/<run_name>/calibration_metrics.json
```

Команда:

```bash
make calibrate CONFIG=configs/full_finetune.yaml
```

---

## 11. Реализовать inference

Файлы:

```
src/transferlab/inference/predictor.py
src/transferlab/inference/abstention.py
scripts/predict.py
```

**Predictor:**

```python
predict(text: str) -> Prediction
predict_batch(texts: list[str]) -> list[Prediction]
```

Ответ:

```json
{
  "label": "card_payment_fee_charged",
  "confidence": 0.91,
  "abstained": false
}
```

**Abstention:**

```
abstained = confidence < threshold
```

Команда:

```bash
make predict CONFIG=configs/full_finetune.yaml TEXT="I tried to make a payment but my card was declined."
```

---

## 12. Реализовать FastAPI serving

Файлы:

```
src/transferlab/serving/api.py
src/transferlab/serving/schemas.py
scripts/serve.py
```

Endpoints:

```
GET  /health
GET  /readiness
POST /predict
```

Важно:

- ML-код не должен быть внутри route handlers
- routes только вызывают `Predictor`

Команда:

```bash
make serve CONFIG=configs/full_finetune.yaml
```

---

## 13. Реализовать robustness datasets

Файлы:

```
src/transferlab/data/robustness.py
scripts/evaluate_robustness.py
```

Генерировать:

```
data/robustness/test_typos.csv
data/robustness/test_word_dropout.csv
```

Noise-функции:

```
char deletion
char swap
word dropout
punctuation removal
truncation
```

Сравнивать:

```
clean_test_metrics
typos_test_metrics
word_dropout_metrics
```

Сохранять:

```
artifacts/reports/<run_name>/robustness.json
```

Команда:

```bash
make robustness CONFIG=configs/full_finetune.yaml
```

---

## 14. Реализовать DAPT

Файлы:

```
src/transferlab/dapt/mlm_trainer.py
scripts/run_dapt.py
```

Pipeline:

```
Banking77 train texts
  ↓
AutoModelForMaskedLM
  ↓
MLM training (15% random masking)
  ↓
save checkpoint
  ↓
use checkpoint for classification fine-tuning
```

Команды:

```bash
make train CONFIG=configs/dapt_then_finetune.yaml   # DAPT step
make train CONFIG=configs/dapt_then_finetune.yaml   # fine-tune step
```

Сохранять:

```
artifacts/dapt/
```

---

## 15. Экспериментальный suite

Файл:

```
scripts/run_experiment_suite.py
```

Запускает все 5 стратегий:

```
frozen_encoder
full_finetune
gradual_unfreezing
lora
dapt_then_finetune
```

Для каждой:

```
DAPT (if applicable)
→ train
→ evaluate
→ analyze-errors
→ calibrate
→ robustness
```

Собирает результаты:

```
artifacts/reports/experiment_summary.csv
```

Колонки:

```
strategy
trainable_ratio
accuracy
f1_macro
f1_weighted
ece_before
ece_after
typos_accuracy
word_dropout_accuracy
```

Команда:

```bash
make suite
```

---

## 16. Добавить тесты

```
tests/test_data_loader.py
tests/test_data_preprocessing.py
tests/test_data_splitting.py
tests/test_data_tokenization.py
tests/test_data_robustness.py
tests/test_models_loading.py
tests/test_models_freezing.py
tests/test_models_lora.py
tests/test_training_strategies.py
tests/test_dapt_mlm_trainer.py
tests/test_utils_io.py
tests/test_utils_device.py
tests/test_inference_predictor.py
tests/test_inference_abstention.py
tests/test_api.py
tests/test_train_script.py
tests/test_evaluate_script.py
tests/test_calibrate_script.py
tests/test_run_dapt_script.py
tests/test_evaluate_robustness_script.py
tests/test_prepare_data.py
tests/test_run_experiment_suite.py
```

Проверять:

- данные грузятся
- split стратифицированный
- label mapping корректный (77 классов)
- model forward работает
- метрики считаются
- calibration не ломается
- predictor возвращает schema
- API отвечает

Команда:

```bash
make test
```

---

## 17. Docker

`Dockerfile` должен уметь:

- установить зависимости
- скопировать `src`, `scripts`, `configs`
- запустить API через uvicorn

Artifacts и data монтируются как volumes (не копируются в образ):

```bash
make docker-build
make docker-run
```

Или через docker-compose:

```bash
make docker-compose-up
make docker-compose-down
```

---

## 18. Makefile

Ключевые команды:

```makefile
prepare-data:
    python scripts/prepare_data.py

train:
    python scripts/train.py --config $(CONFIG)

evaluate:
    python scripts/evaluate.py --config $(CONFIG)

analyze-errors:
    python scripts/analyze_errors.py --config $(CONFIG)

calibrate:
    python scripts/calibrate.py --config $(CONFIG)

robustness:
    python scripts/evaluate_robustness.py --config $(CONFIG)

serve:
    python scripts/serve.py --config $(CONFIG)

suite:
    python scripts/run_experiment_suite.py

test:
    pytest tests/ -v

check:
    make format-check lint typecheck test
```

---

## 19. README и docs

README должен содержать:

- цель проекта
- архитектуру
- supported strategies
- как подготовить данные (Banking77)
- как обучить baseline (full_finetune)
- как обучить LoRA
- как запустить DAPT
- как оценить модель
- как запустить API и Docker
- результаты экспериментов (experiment_summary.csv)

---

## Рекомендуемый порядок реализации

### Этап 1 — минимальный working baseline

```
1. project skeleton
2. config
3. prepare_data (Banking77)
4. tokenization
5. model factory (DistilBERT, 77 классов)
6. full_finetune training
7. evaluate
```

**Результат:** модель обучается и выдаёт метрики.

---

### Этап 2 — transfer learning strategies

```
8.  frozen encoder
9.  LoRA
10. gradual unfreezing
```

**Результат:** можно сравнивать стратегии.

---

### Этап 3 — production-quality evaluation

```
11. error analysis
12. calibration
13. abstention
14. robustness evaluation
```

**Результат:** проект становится сильно выше обычного fine-tune.

---

### Этап 4 — serving

```
15. Predictor
16. FastAPI
17. Docker
18. API tests
```

**Результат:** модель доступна как сервис.

---

### Этап 5 — DAPT и финальный suite

```
19. MLM pretraining (Banking77 corpus)
20. DAPT → fine-tune
21. run_experiment_suite
22. summary report
23. README polish
```

**Результат:** полноценный transfer-learning проект.
