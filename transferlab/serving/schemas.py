"""Pydantic request/response schemas for the Banking77 intents classification API.

No FastAPI or ML library imports here — pure schema definitions only.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class PredictRequest(BaseModel):
    """Single-text prediction request."""

    text: str = Field(..., description="Input text to classify.")

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace-only")
        return value


class BatchPredictRequest(BaseModel):
    """Batch prediction request (up to 128 texts)."""

    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=128,
        description="List of texts to classify. Between 1 and 128 items.",
    )

    @model_validator(mode="after")
    def each_text_must_not_be_blank(self) -> BatchPredictRequest:
        for i, text in enumerate(self.texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"texts[{i}] must be a non-empty, non-whitespace string")
        return self


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------


class PredictionResponse(BaseModel):
    """Result for a single prediction, mirroring the Predictor.predict() dict."""

    label: str = Field(..., description="Final predicted label (or 'ABSTAIN').")
    raw_label: str = Field(..., description="Top label before abstention logic.")
    confidence: float = Field(..., description="Probability of the top label.")
    abstained: bool = Field(..., description="Whether the model abstained.")
    probabilities: dict[str, float] = Field(..., description="Per-label probability mapping.")
    model_dir: str = Field(..., description="Path of the loaded model directory.")
    temperature: float | None = Field(
        None, description="Temperature scalar used for calibration, if any."
    )


class BatchPredictionResponse(BaseModel):
    """Results for a batch prediction request."""

    predictions: list[PredictionResponse] = Field(
        ..., description="Ordered list of prediction results."
    )
    count: int = Field(..., description="Number of predictions returned.")


class HealthResponse(BaseModel):
    """Liveness probe response."""

    status: str = Field(..., description="Always 'ok' when the process is alive.")


class ReadyResponse(BaseModel):
    """Readiness probe response."""

    status: str = Field(..., description="'ok' when the model is loaded and ready to serve.")
    model_loaded: bool = Field(..., description="Whether the model is loaded.")


class ModelInfoResponse(BaseModel):
    """Static metadata about the loaded model."""

    model_dir: str = Field(..., description="Path of the loaded model directory.")
    labels: list[str] = Field(..., description="Ordered list of class labels.")
    temperature: float | None = Field(
        None, description="Temperature scalar used for calibration, if any."
    )
    abstention_threshold: float = Field(
        ..., description="Minimum confidence required to emit a concrete label."
    )
    max_length: int = Field(
        ..., description="Maximum token sequence length passed to the tokenizer."
    )
    device: str = Field(..., description="Device the model is loaded on.")
