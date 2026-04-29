from transformers import AutoModelForSequenceClassification, PreTrainedModel


def build_sequence_classifier(
    model_name: str = "distilbert-base-uncased",
    num_labels: int = 2,
    id2label: dict[int, str] | None = None,
    label2id: dict[str, int] | None = None,
) -> PreTrainedModel:
    """Load a pretrained sequence classification model.

    Downloads a HuggingFace checkpoint and attaches a classification head
    with ``num_labels`` outputs. Passing ``id2label`` / ``label2id`` embeds
    the label mapping into the model config so predictions are human-readable;
    both dicts must be provided together and must be consistent with each other
    and with ``num_labels``.

    Args:
        model_name: HuggingFace model identifier or local path.
        num_labels: Number of target classes (must be >= 2).
        id2label: Optional mapping from integer class index to label string.
        label2id: Optional mapping from label string to integer class index.

    Returns:
        A ``PreTrainedModel`` instance ready for fine-tuning or inference.
    """
    if num_labels < 2:
        raise ValueError(f"num_labels must be >= 2, got {num_labels}.")

    if (id2label is None) != (label2id is None):
        raise ValueError(
            "id2label and label2id must both be provided or both be None."
        )

    if id2label is not None and label2id is not None:
        if len(id2label) != num_labels:
            raise ValueError(
                f"id2label has {len(id2label)} entries but num_labels={num_labels}."
            )
        if len(label2id) != num_labels:
            raise ValueError(
                f"label2id has {len(label2id)} entries but num_labels={num_labels}."
            )
        for idx, label in id2label.items():
            if label2id.get(label) != idx:
                raise ValueError(
                    f"id2label and label2id are inconsistent at index {idx}: "
                    f"id2label[{idx}]={label!r}, label2id[{label!r}]={label2id.get(label)!r}."
                )

    return AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
