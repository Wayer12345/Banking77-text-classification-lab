"""FastAPI app factory for the Banking77 intents classification serving layer.

Thin HTTP wrapper around :class:`transferlab.inference.predictor.Predictor`.
No ML logic lives here — all inference is delegated to the Predictor.

No torch/transformers imports at module level so the API process can start
(and run health checks) even when ML dependencies are unavailable on the
serving host.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Request

from transferlab.serving.schemas import (
    BatchPredictionResponse,
    BatchPredictRequest,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    PredictRequest,
    ReadyResponse,
)

logger = logging.getLogger(__name__)

_APP_TITLE = "Banking77 intents Classification API"
_APP_VERSION = "0.1.0"


# ---------------------------------------------------------------------------
# Dependency helpers
# ---------------------------------------------------------------------------


def get_predictor(request: Request):
    """Extract the Predictor from app state, raising 503 if unavailable."""
    predictor = request.app.state.predictor
    if predictor is None:
        error_detail = getattr(request.app.state, "startup_error", "Model not loaded.")
        raise HTTPException(status_code=503, detail=f"Service unavailable: {error_detail}")
    return predictor


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app(
    predictor=None,
    predictor_settings: dict[str, Any] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Either accepts a ready-made ``predictor`` instance (useful in tests) or
    builds one from ``predictor_settings`` at creation time.  If construction
    fails the app still starts but ``/ready`` reports *not_ready* and all
    model-dependent endpoints return 503.

    Args:
        predictor: An already-constructed Predictor instance, or ``None``.
        predictor_settings: Keyword arguments forwarded to ``Predictor(...)``
            when ``predictor`` is ``None``.  Ignored when ``predictor`` is
            provided.

    Returns:
        Configured ``FastAPI`` application.
    """
    app = FastAPI(title=_APP_TITLE, version=_APP_VERSION)

    # ------------------------------------------------------------------
    # Resolve predictor
    # ------------------------------------------------------------------
    if predictor is not None:
        app.state.predictor = predictor
        app.state.startup_error = None
    else:
        settings = predictor_settings or {}
        try:
            from transferlab.inference.predictor import Predictor  # lazy import

            app.state.predictor = Predictor(**settings)
            app.state.startup_error = None
            logger.info("Predictor loaded successfully.")
        except Exception as exc:  # noqa: BLE001
            app.state.predictor = None
            app.state.startup_error = str(exc)
            logger.error("Failed to load Predictor: %s", exc)

    # ------------------------------------------------------------------
    # Routes
    # ------------------------------------------------------------------

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health() -> HealthResponse:
        """Liveness probe — always returns ok while the process is alive."""
        return HealthResponse(status="ok")

    @app.get("/ready", response_model=ReadyResponse, tags=["ops"])
    def ready(request: Request) -> ReadyResponse:
        """Readiness probe — reports whether the model is loaded."""
        loaded = request.app.state.predictor is not None
        return ReadyResponse(
            status="ready" if loaded else "not_ready",
            model_loaded=loaded,
        )

    @app.get("/model-info", response_model=ModelInfoResponse, tags=["model"])
    def model_info(request: Request) -> ModelInfoResponse:
        """Return static metadata about the loaded model."""
        p = get_predictor(request)
        labels = [p.id2label[i] for i in sorted(p.id2label)]
        return ModelInfoResponse(
            model_dir=str(p.model_dir),
            labels=labels,
            temperature=p.temperature,
            abstention_threshold=p.abstention_threshold,
            max_length=p.max_length,
            device=str(p.device),
        )

    @app.post("/predict", response_model=PredictionResponse, tags=["inference"])
    def predict(body: PredictRequest, request: Request) -> PredictionResponse:
        """Classify a single text."""
        p = get_predictor(request)
        try:
            result = p.predict(body.text)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unexpected error during prediction.")
            raise HTTPException(status_code=500, detail="Internal server error.") from exc
        return PredictionResponse(**result)

    @app.post(
        "/predict_batch",
        response_model=BatchPredictionResponse,
        tags=["inference"],
    )
    def predict_batch(body: BatchPredictRequest, request: Request) -> BatchPredictionResponse:
        """Classify a batch of texts."""
        p = get_predictor(request)
        try:
            results = p.predict_batch(body.texts)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unexpected error during batch prediction.")
            raise HTTPException(status_code=500, detail="Internal server error.") from exc
        predictions = [PredictionResponse(**r) for r in results]
        return BatchPredictionResponse(predictions=predictions, count=len(predictions))

    return app
