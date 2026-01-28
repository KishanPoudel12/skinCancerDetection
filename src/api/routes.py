"""API Routes"""
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
import time
from typing import Optional

from src.api.schemas import (
    HealthResponse, PredictionResponse, TopKResponse,
    TopKItem, Base64Request
)
from src.predictor import SkinCancerPredictor
from src.utils import process_upload_file, decode_base64_image
from src.config import settings

router = APIRouter()

# Singleton predictor instance
predictor = SkinCancerPredictor()


def get_predictor():
    """Dependency to ensure model is loaded"""
    if not predictor.loaded:
        try:
            predictor.load()
        except FileNotFoundError:
            raise HTTPException(
                503,
                f"Model not found at {settings.MODEL_PATH}. "
                "Run 'python train.py' first to train a model."
            )
    return predictor


@router.get("/", tags=["General"])
async def root():
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "endpoints": {
            "health": "/api/v1/health",
            "predict": "/api/v1/predict (POST)",
            "docs": "/docs"
        }
    }


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    model_exists = predictor.loaded
    return HealthResponse(
        status="healthy" if model_exists else "no_model",
        model_loaded=model_exists,
        version=settings.APP_VERSION
    )


@router.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"]
)
async def predict_file(
        file: UploadFile = File(...),
        _: SkinCancerPredictor = Depends(get_predictor)
):
    """Upload image for classification"""
    start = time.time()

    image = await process_upload_file(file)
    result = predictor.predict(image)
    result['processing_time_ms'] = (time.time() - start) * 1000

    return PredictionResponse(**result)


@router.post(
    "/predict/base64",
    response_model=PredictionResponse,
    tags=["Prediction"]
)
async def predict_base64(
        req: Base64Request,
        _: SkinCancerPredictor = Depends(get_predictor)
):
    """Predict from base64 string"""
    start = time.time()

    image = decode_base64_image(req.image)
    result = predictor.predict(image)
    result['processing_time_ms'] = (time.time() - start) * 1000

    return PredictionResponse(**result)


@router.post(
    "/predict/top-k",
    response_model=TopKResponse,
    tags=["Prediction"]
)
async def predict_top_k(
        file: UploadFile = File(...),
        k: int = 3,
        _: SkinCancerPredictor = Depends(get_predictor)
):
    """Get top K predictions"""
    start = time.time()

    image = await process_upload_file(file)
    predictions = predictor.predict_top_k(image, k=k)

    return TopKResponse(
        predictions=[TopKItem(**p) for p in predictions],
        total_classes=len(settings.CLASS_NAMES),
        processing_time_ms=(time.time() - start) * 1000
    )