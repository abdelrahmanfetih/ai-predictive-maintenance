import os
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, FiniteFloat

from api.metrics import setup_monitoring
from src.predict import predict_rul
from src.explainability import ExplainabilityService
from src.preprocessing import RULPreprocessor, RAW_COLUMNS


MODEL_URIS = {
    "lstm": "models:/FD001-LSTM/1",
    "transformer": "models:/FD001-TRANSFORMER/1"
}

models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):

    mlflow.set_tracking_uri(
        os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://127.0.0.1:5000"
        )
    )

    for name, uri in MODEL_URIS.items():
        models[name] = mlflow.pytorch.load_model(uri)
        print(f"Loaded model: {name}")

    app.state.preprocessor = RULPreprocessor()
    print("Preprocessor loaded successfully")

    app.state.explainer = ExplainabilityService(models)
    print("Explainability service ready")

    yield

    models.clear()


app = FastAPI(
    title="AI Predictive Maintenance API",
    description="Aircraft Engine Remaining Useful Life Prediction",
    version="1.0.0",
    lifespan=lifespan
)


setup_monitoring(app)


SensorRow = Annotated[
    list[FiniteFloat],
    Field(min_length=16, max_length=16)
]


class PredictionRequest(BaseModel):

    model: Literal["lstm", "transformer"] = "transformer"

    sensor_data: Annotated[
        list[SensorRow],
        Field(min_length=30, max_length=30)
    ]


class PredictionResponse(BaseModel):

    model: str
    model_version: str
    predicted_rul: float
    unit: str


@app.get("/")
def root():

    return {
        "service": "AI Predictive Maintenance",
        "version": "1.0.0",
        "dataset": "NASA C-MAPSS FD001"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "loaded_models": list(models.keys())
    }


@app.get("/models")
def available_models():

    return {
        name: {
            "version": "1",
            "uri": uri
        }
        for name, uri in MODEL_URIS.items()
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):

    sample = np.asarray(
        request.sensor_data,
        dtype=np.float32
    )

    model = models[request.model]

    try:
        prediction = predict_rul(model, sample)

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    if not np.isfinite(prediction):
        raise HTTPException(
            status_code=500,
            detail="Invalid model prediction"
        )

    return PredictionResponse(
        model=request.model,
        model_version="1",
        predicted_rul=round(prediction, 4),
        unit="cycles"
    )


RawSensorRow = Annotated[
    list[FiniteFloat],
    Field(min_length=26, max_length=26)
]


class RawPredictionRequest(BaseModel):

    model: Literal["lstm", "transformer"] = "transformer"

    sensor_data: Annotated[
        list[RawSensorRow],
        Field(
            min_length=30,
            max_length=1000,
            description="Column order: " + ", ".join(RAW_COLUMNS)
        )
    ]


def prepare_raw_sample(
    payload: RawPredictionRequest,
    request: Request
):

    dataframe = pd.DataFrame(
        payload.sensor_data,
        columns=RAW_COLUMNS
    )

    engine_ids = dataframe["engine_id"].to_numpy()

    if np.any(engine_ids < 1) or np.any(engine_ids % 1 != 0):
        raise HTTPException(
            status_code=422,
            detail="Engine IDs must be positive integers"
        )

    try:
        sample = request.app.state.preprocessor.transform(
            dataframe
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    return sample


@app.post("/predict/raw", response_model=PredictionResponse)
def predict_raw(
    payload: RawPredictionRequest,
    request: Request
):

    sample = prepare_raw_sample(payload, request)

    return predict(
        PredictionRequest(
            model=payload.model,
            sensor_data=sample.tolist()
        )
    )


class ExplanationRequest(PredictionRequest):

    method: Literal["ig", "shap"] = "ig"


class RawExplanationRequest(RawPredictionRequest):

    method: Literal["ig", "shap"] = "ig"


def run_explanation(payload, request, sample):

    try:
        return request.app.state.explainer.explain(
            model_name=payload.model,
            sample=sample,
            method=payload.method
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except RuntimeError as error:
        raise HTTPException(
            status_code=500,
            detail="Explanation consistency check failed"
        ) from error


@app.post("/explain")
def explain(
    payload: ExplanationRequest,
    request: Request
):

    sample = np.asarray(
        payload.sensor_data,
        dtype=np.float32
    )

    return run_explanation(payload, request, sample)


@app.post("/explain/raw")
def explain_raw(
    payload: RawExplanationRequest,
    request: Request
):

    sample = prepare_raw_sample(payload, request)

    return run_explanation(payload, request, sample)
