"""Pure decision-logic functions for inference-time abstention.

No model, tokenizer, config, or I/O dependencies — only standard library.
"""


def should_abstain(
    confidence: float,
    threshold: float = 0.5,
) -> bool:
    """Return True when confidence is below threshold, signalling abstention."""
    if not (0.0 <= confidence <= 1.0):
        raise ValueError(
            f"confidence must be in [0.0, 1.0], got {confidence!r}"
        )
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(
            f"threshold must be in [0.0, 1.0], got {threshold!r}"
        )
    return confidence < threshold


def apply_abstention(
    label: str,
    confidence: float,
    threshold: float = 0.5,
    abstain_label: str = "ABSTAIN",
) -> tuple[str, bool]:
    """Apply abstention logic to a single prediction.

    Returns (abstain_label, True) when confidence is below threshold,
    otherwise returns (label, False).
    """
    abstained = should_abstain(confidence, threshold)
    if abstained:
        return abstain_label, True
    return label, False


def validate_probability_distribution(
    probabilities: dict[str, float],
    tolerance: float = 1e-6,
) -> None:
    """Raise ValueError if probabilities is not a valid probability distribution.

    Checks that the dict is non-empty, all values lie in [0.0, 1.0], and
    the values sum to 1.0 within the given tolerance.
    """
    if not probabilities:
        raise ValueError("probabilities must not be empty")

    for label, prob in probabilities.items():
        if not (0.0 <= prob <= 1.0):
            raise ValueError(
                f"probability for label {label!r} must be in [0.0, 1.0], got {prob!r}"
            )

    total = sum(probabilities.values())
    if abs(total - 1.0) > tolerance:
        raise ValueError(
            f"probabilities must sum to 1.0 (±{tolerance}), got {total!r}"
        )


def get_top_prediction(
    probabilities: dict[str, float],
) -> tuple[str, float]:
    """Return the label and confidence with the highest probability."""
    validate_probability_distribution(probabilities)
    top_label = max(probabilities, key=probabilities.__getitem__)
    return top_label, probabilities[top_label]


def predict_with_abstention(
    probabilities: dict[str, float],
    threshold: float = 0.5,
    abstain_label: str = "ABSTAIN",
) -> dict[str, object]:
    """Run a full prediction with abstention from a probability distribution.

    Validates probabilities, finds the top label, and applies abstention.

    Args:
        probabilities: Mapping from class label to predicted probability.
        threshold: Minimum confidence required to emit a concrete label.
        abstain_label: Label to use when the model abstains.

    Returns:
        Dict with keys:
            - ``label``: final label (abstain_label if abstained, else top label)
            - ``raw_label``: top label before abstention
            - ``confidence``: probability of the top label
            - ``abstained``: True if the model abstained
    """
    raw_label, confidence = get_top_prediction(probabilities)
    final_label, abstained = apply_abstention(
        raw_label, confidence, threshold, abstain_label
    )
    return {
        "label": final_label,
        "raw_label": raw_label,
        "confidence": confidence,
        "abstained": abstained,
    }
