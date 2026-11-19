from contextlib import asynccontextmanager
import logging
from typing import Annotated

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from instrumentation import instrument
from train_model import MODEL_PATH

logger = logging.getLogger(__name__)
Measurement = Annotated[float, Field(gt=0, le=20, strict=True, allow_inf_nan=False)]


class PredictionRequest(BaseModel):
    sepal_length: Measurement
    sepal_width: Measurement
    petal_length: Measurement
    petal_width: Measurement


class PredictionResponse(BaseModel):
    predicted_class: int
    predicted_species: str
    confidence: float
    probabilities: dict[str, float]
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.model_bundle = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        logger.warning("Iris artifact is missing. Run train_model.py.")
        app.state.model_bundle = None
    try:
        yield
    finally:
        app.state.model_bundle = None


app = FastAPI(title="Monitored Iris Classification API", version="1.0.0", lifespan=lifespan)
instrument(app)


def require_model(request: Request):
    bundle = request.app.state.model_bundle
    if bundle is None:
        raise HTTPException(status_code=503, detail="The Iris model is unavailable.")
    return bundle


@app.get("/")
def root():
    return {"message": "Welcome to the Iris Classification API",
            "documentation": "/docs", "health_check": "/health"}


@app.get("/health", responses={503: {"description": "Model unavailable"}})
def health(request: Request):
    ready = request.app.state.model_bundle is not None
    return JSONResponse({"status": "healthy" if ready else "unhealthy", "model_loaded": ready},
                        status_code=200 if ready else 503)


@app.get("/model-info", responses={503: {"description": "Model unavailable"}})
def model_info(request: Request):
    bundle = require_model(request)
    return {"model_type": type(bundle["model"]).__name__,
            **{name: bundle[name] for name in
               ("model_version", "feature_names", "target_names", "test_accuracy")}}


@app.post("/predict", response_model=PredictionResponse, responses={
    500: {"description": "Prediction failed"}, 503: {"description": "Model unavailable"},
})
def predict(data: PredictionRequest, request: Request):
    bundle = require_model(request)
    model = bundle["model"]
    target_names = bundle["target_names"]
    features = [[data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]]
    try:
        predicted_class = int(model.predict(features)[0])
        probabilities = {
            target_names[int(label)]: round(float(probability), 4)
            for label, probability in zip(model.classes_, model.predict_proba(features)[0], strict=True)
        }
    except Exception:
        logger.exception("Iris prediction failed")
        raise HTTPException(status_code=500, detail="The model could not generate a prediction.") from None
    species = target_names[predicted_class]
    return PredictionResponse(predicted_class=predicted_class, predicted_species=species,
                              confidence=probabilities[species], probabilities=probabilities,
                              model_version=bundle["model_version"])
