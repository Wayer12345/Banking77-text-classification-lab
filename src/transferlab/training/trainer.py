"""Factory function that assembles a ready-to-use HF Trainer instance."""

from transformers import DataCollatorWithPadding, Trainer, TrainingArguments

from transferlab.evaluation.metrics import compute_classification_metrics


def build_trainer(
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    output_dir: str,
    learning_rate: float = 2e-5,
    per_device_train_batch_size: int = 16,
    per_device_eval_batch_size: int = 16,
    num_train_epochs: int = 3,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    logging_steps: int = 50,
    save_total_limit: int = 2,
) -> Trainer:
    """Build and return a configured HF Trainer without starting training.

    Creates a ``DataCollatorWithPadding``, ``TrainingArguments``, and
    ``Trainer`` wired together with ``compute_classification_metrics``.
    The caller is responsible for calling ``trainer.train()``.

    Args:
        model: A pre-loaded ``PreTrainedModel`` for sequence classification.
        tokenizer: The matching ``PreTrainedTokenizerBase``.
        train_dataset: Tokenized training dataset.
        eval_dataset: Tokenized evaluation dataset.
        output_dir: Directory where checkpoints will be written.
        learning_rate: Peak learning rate for AdamW.
        per_device_train_batch_size: Batch size per GPU/CPU during training.
        per_device_eval_batch_size: Batch size per GPU/CPU during evaluation.
        num_train_epochs: Total number of training epochs.
        weight_decay: L2 penalty applied to all non-bias/norm parameters.
        warmup_ratio: Fraction of total steps used for linear LR warm-up.
        logging_steps: Number of update steps between loss log entries.
        save_total_limit: Maximum number of checkpoints to keep on disk.

    Returns:
        A ``transformers.Trainer`` instance ready for ``.train()``.
    """
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        num_train_epochs=num_train_epochs,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=logging_steps,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=save_total_limit,
        report_to="none",
    )

    return Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_classification_metrics,
    )
