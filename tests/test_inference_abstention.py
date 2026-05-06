"""Tests for transferlab.inference.abstention — pure decision-logic functions only."""

import pytest

from transferlab.inference.abstention import (
    apply_abstention,
    get_top_prediction,
    predict_with_abstention,
    should_abstain,
    validate_probability_distribution,
)

# ---------------------------------------------------------------------------
# should_abstain
# ---------------------------------------------------------------------------


def test_should_abstain_when_confidence_below_threshold():
    assert should_abstain(confidence=0.49, threshold=0.5) is True


def test_should_not_abstain_when_confidence_equal_threshold():
    assert should_abstain(confidence=0.5, threshold=0.5) is False


def test_should_not_abstain_when_confidence_above_threshold():
    assert should_abstain(confidence=0.9, threshold=0.5) is False


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_should_abstain_rejects_invalid_confidence(confidence: float):
    with pytest.raises(ValueError):
        should_abstain(confidence=confidence, threshold=0.5)


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_should_abstain_rejects_invalid_threshold(threshold: float):
    with pytest.raises(ValueError):
        should_abstain(confidence=0.5, threshold=threshold)


# ---------------------------------------------------------------------------
# apply_abstention
# ---------------------------------------------------------------------------


def test_apply_abstention_returns_abstain_label():
    result = apply_abstention(label="card_arrival", confidence=0.4, threshold=0.5)
    assert result == ("ABSTAIN", True)


def test_apply_abstention_keeps_label_when_confident():
    result = apply_abstention(label="card_arrival", confidence=0.9, threshold=0.5)
    assert result == ("card_arrival", False)


def test_apply_abstention_supports_custom_abstain_label():
    result = apply_abstention(
        label="card_arrival", confidence=0.4, threshold=0.5, abstain_label="uncertain"
    )
    assert result == ("uncertain", True)


# ---------------------------------------------------------------------------
# validate_probability_distribution
# ---------------------------------------------------------------------------


def test_validate_probability_distribution_success():
    validate_probability_distribution({"balance": 0.2, "card_arrival": 0.7, "transfer_fee": 0.1})


def test_validate_probability_distribution_rejects_empty_dict():
    with pytest.raises(ValueError):
        validate_probability_distribution({})


def test_validate_probability_distribution_rejects_probability_below_zero():
    with pytest.raises(ValueError):
        validate_probability_distribution({"a": -0.1, "b": 1.1})


def test_validate_probability_distribution_rejects_probability_above_one():
    with pytest.raises(ValueError):
        validate_probability_distribution({"a": 1.2, "b": -0.2})


def test_validate_probability_distribution_rejects_sum_not_one():
    with pytest.raises(ValueError):
        validate_probability_distribution({"a": 0.4, "b": 0.4})


def test_validate_probability_distribution_allows_small_tolerance():
    validate_probability_distribution({"a": 0.3333333, "b": 0.3333333, "c": 0.3333334})


# ---------------------------------------------------------------------------
# get_top_prediction
# ---------------------------------------------------------------------------


def test_get_top_prediction_success():
    label, confidence = get_top_prediction(
        {"balance": 0.2, "card_arrival": 0.7, "transfer_fee": 0.1}
    )
    assert label == "card_arrival"
    assert confidence == 0.7


def test_get_top_prediction_validates_probabilities():
    with pytest.raises(ValueError):
        get_top_prediction({"a": 0.4, "b": 0.4})


# ---------------------------------------------------------------------------
# predict_with_abstention
# ---------------------------------------------------------------------------


def test_predict_with_abstention_confident():
    result = predict_with_abstention(
        probabilities={"balance": 0.1, "card_arrival": 0.8, "transfer_fee": 0.1},
        threshold=0.5,
    )
    assert result["label"] == "card_arrival"
    assert result["raw_label"] == "card_arrival"
    assert result["confidence"] == 0.8
    assert result["abstained"] is False


def test_predict_with_abstention_abstained():
    result = predict_with_abstention(
        probabilities={"balance": 0.3, "card_arrival": 0.4, "transfer_fee": 0.3},
        threshold=0.5,
    )
    assert result["label"] == "ABSTAIN"
    assert result["raw_label"] == "card_arrival"
    assert result["confidence"] == 0.4
    assert result["abstained"] is True


def test_predict_with_abstention_custom_abstain_label():
    result = predict_with_abstention(
        probabilities={"balance": 0.3, "card_arrival": 0.4, "transfer_fee": 0.3},
        threshold=0.5,
        abstain_label="uncertain",
    )
    assert result["label"] == "uncertain"


def test_predict_with_abstention_validates_probabilities():
    with pytest.raises(ValueError):
        predict_with_abstention(probabilities={"a": 0.3, "b": 0.3})
