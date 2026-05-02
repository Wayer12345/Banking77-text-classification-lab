"""Error analysis utilities for classification predictions.

Works with a predictions DataFrame produced by evaluate.py.
"""

from __future__ import annotations

import pandas as pd

_REQUIRED_COLUMNS: list[str] = [
    "text",
    "true_label",
    "predicted_label",
    "confidence",
    "correct",
]


def validate_predictions_dataframe(dataframe: pd.DataFrame) -> None:
    """Raise ValueError if the DataFrame is empty or missing required columns."""
    if dataframe.empty:
        raise ValueError("Predictions DataFrame is empty.")

    missing = [col for col in _REQUIRED_COLUMNS if col not in dataframe.columns]
    if missing:
        available = list(dataframe.columns)
        raise ValueError(
            f"Predictions DataFrame is missing columns: {missing}. Available columns: {available}."
        )


def compute_confusion_pairs(
    dataframe: pd.DataFrame,
    top_n: int = 20,
) -> pd.DataFrame:
    """Return the most frequent (true_label, predicted_label) error pairs.

    Only incorrect predictions are considered. Result is sorted by count desc.
    Returns an empty DataFrame with the expected columns when there are no errors.
    """
    _empty = pd.DataFrame(columns=["true_label", "predicted_label", "count"])

    errors = dataframe[dataframe["correct"] == False]  # noqa: E712
    if errors.empty:
        return _empty

    pairs = (
        errors.groupby(["true_label", "predicted_label"], sort=False)
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return pairs[["true_label", "predicted_label", "count"]]


def compute_per_class_error_summary(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return per-class error statistics sorted by errors desc, accuracy asc."""
    rows: list[dict] = []

    for label, group in dataframe.groupby("true_label", sort=False):
        total = len(group)
        correct = int((group["correct"] == True).sum())  # noqa: E712
        errors = total - correct
        accuracy = correct / total if total > 0 else 0.0
        avg_confidence = float(group["confidence"].mean())

        error_mask = group["correct"] == False  # noqa: E712
        error_rows = group[error_mask]
        avg_confidence_errors = (
            float(error_rows["confidence"].mean()) if not error_rows.empty else float("nan")
        )
        high_confidence_errors = int((error_mask & (group["confidence"] >= 0.8)).sum())

        rows.append(
            {
                "label": label,
                "total": total,
                "correct": correct,
                "errors": errors,
                "accuracy": round(accuracy, 4),
                "avg_confidence": round(avg_confidence, 4),
                "avg_confidence_errors": (
                    round(avg_confidence_errors, 4)
                    if avg_confidence_errors == avg_confidence_errors  # NaN check
                    else float("nan")
                ),
                "high_confidence_errors": high_confidence_errors,
            }
        )

    result = pd.DataFrame(
        rows,
        columns=[
            "label",
            "total",
            "correct",
            "errors",
            "accuracy",
            "avg_confidence",
            "avg_confidence_errors",
            "high_confidence_errors",
        ],
    )

    if result.empty:
        return result

    return result.sort_values(["errors", "accuracy"], ascending=[False, True]).reset_index(
        drop=True
    )


def get_high_confidence_errors(
    dataframe: pd.DataFrame,
    threshold: float = 0.8,
    top_n: int = 50,
) -> pd.DataFrame:
    """Return incorrect predictions where the model was highly confident.

    Sorted by confidence desc, limited to top_n rows.
    """
    mask = (dataframe["correct"] == False) & (dataframe["confidence"] >= threshold)  # noqa: E712
    return (
        dataframe[mask]
        .sort_values("confidence", ascending=False)
        .head(top_n)
        .reset_index(drop=True)[["text", "true_label", "predicted_label", "confidence"]]
    )


def get_low_confidence_correct(
    dataframe: pd.DataFrame,
    threshold: float = 0.5,
    top_n: int = 50,
) -> pd.DataFrame:
    """Return correct predictions where the model had low confidence.

    Sorted by confidence asc, limited to top_n rows.
    """
    mask = (dataframe["correct"] == True) & (dataframe["confidence"] <= threshold)  # noqa: E712
    return (
        dataframe[mask]
        .sort_values("confidence", ascending=True)
        .head(top_n)
        .reset_index(drop=True)[["text", "true_label", "predicted_label", "confidence"]]
    )


def get_worst_classes(
    per_class_summary: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return the top_n classes with lowest accuracy and most errors."""
    return (
        per_class_summary.sort_values(["accuracy", "errors"], ascending=[True, False])
        .head(top_n)
        .reset_index(drop=True)
    )


def build_error_analysis_report(
    dataframe: pd.DataFrame,
    high_confidence_threshold: float = 0.8,
    low_confidence_threshold: float = 0.5,
    top_n: int = 20,
) -> dict[str, object]:
    """Build a JSON-serialisable error analysis report from a predictions DataFrame.

    Args:
        dataframe: Predictions DataFrame produced by evaluate.py.
        high_confidence_threshold: Confidence cutoff for high-confidence errors.
        low_confidence_threshold: Confidence cutoff for low-confidence correct.
        top_n: Maximum rows for confusion pairs and worst-class tables.

    Returns:
        A dict with aggregate statistics and sub-reports. All DataFrames are
        converted to list[dict] so the result can be passed directly to json.dump.
    """
    validate_predictions_dataframe(dataframe)

    total_examples = len(dataframe)
    correct_mask = dataframe["correct"] == True  # noqa: E712
    error_mask = ~correct_mask

    total_errors = int(error_mask.sum())
    overall_accuracy = round(float(correct_mask.mean()), 4)
    average_confidence = round(float(dataframe["confidence"].mean()), 4)
    average_confidence_correct = (
        round(float(dataframe.loc[correct_mask, "confidence"].mean()), 4)
        if correct_mask.any()
        else float("nan")
    )
    average_confidence_errors = (
        round(float(dataframe.loc[error_mask, "confidence"].mean()), 4)
        if error_mask.any()
        else float("nan")
    )

    confusion_pairs = compute_confusion_pairs(dataframe, top_n=top_n)
    per_class_summary = compute_per_class_error_summary(dataframe)
    worst_classes = get_worst_classes(per_class_summary, top_n=top_n)
    high_confidence_errors = get_high_confidence_errors(
        dataframe, threshold=high_confidence_threshold, top_n=top_n
    )
    low_confidence_correct = get_low_confidence_correct(
        dataframe, threshold=low_confidence_threshold, top_n=top_n
    )

    return {
        "total_examples": total_examples,
        "total_errors": total_errors,
        "overall_accuracy": overall_accuracy,
        "average_confidence": average_confidence,
        "average_confidence_correct": average_confidence_correct,
        "average_confidence_errors": average_confidence_errors,
        "confusion_pairs": confusion_pairs.to_dict(orient="records"),
        "per_class_summary": per_class_summary.to_dict(orient="records"),
        "worst_classes": worst_classes.to_dict(orient="records"),
        "high_confidence_errors": high_confidence_errors.to_dict(orient="records"),
        "low_confidence_correct": low_confidence_correct.to_dict(orient="records"),
    }
