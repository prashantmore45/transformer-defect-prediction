"""FastAPI inference service."""

import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from sdp.config import load_config
from sdp.model import build_predictor
from sdp.model.base import Predictor
from sdp.schemas import HealthResponse, PredictionRequest, PredictionResponse
from sdp.taxonomy import NUM_CLASSES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the predictor once at startup; refuse to start if it cannot be built."""
    config = load_config()
    logger.info("Building predictor: %s", config["predictor"]["type"])
    try:
        app.state.predictor = build_predictor(config["predictor"])
    except Exception:
        logger.exception("Could not build the predictor; the service will not start")
        raise
    app.state.config = config
    logger.info("Predictor ready: %s", app.state.predictor.name)
    yield
    logger.info("Shutting down")


config = load_config()

app = FastAPI(
    title=config["api"]["title"],
    version=config["api"]["version"],
    description=(
        "Multiclass defect classification for C++ source code (nine classes). "
        "Scores are uncalibrated model scores, not probabilities."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config["cors"]["allow_origins"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_predictor(request: Request) -> Predictor:
    """Dependency providing the loaded predictor."""
    return request.app.state.predictor


PredictorDep = Annotated[Predictor, Depends(get_predictor)]


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health(predictor: PredictorDep) -> HealthResponse:
    """Liveness check reporting which model is loaded and how it runs."""
    return HealthResponse(
        status="ok",
        model_name=predictor.name,
        num_classes=NUM_CLASSES,
        is_placeholder=predictor.is_placeholder,
        # Optional attributes: only the real predictor has them.
        device=getattr(predictor, "device_name", None),
        precision=getattr(predictor, "precision", None),
        checkpoint_sha256=getattr(predictor, "checkpoint_sha256", None),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(request: PredictionRequest, predictor: PredictorDep) -> PredictionResponse:
    """Classify a source code snippet into a defect category."""
    logger.info("Prediction request: %d characters", len(request.code))
    try:
        return predictor.predict(request.code)
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500, detail="Prediction failed. See the server log."
        ) from None
