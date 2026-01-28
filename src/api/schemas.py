"""Pydantic schemas"""
from pydantic import BaseModel, Field
from typing import Dict, List, Optional

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str

class PredictionResponse(BaseModel):
    class_code: str
    class_name: str
    class_index: int
    confidence: float = Field(..., ge=0, le=1)
    all_probabilities: Dict[str, float]
    is_malignant: bool
    processing_time_ms: Optional[float] = None

class TopKItem(BaseModel):
    rank: int
    class_code: str
    class_name: str
    confidence: float

class TopKResponse(BaseModel):
    predictions: List[TopKItem]
    total_classes: int
    processing_time_ms: Optional[float] = None

class Base64Request(BaseModel):
    image: str
    top_k: Optional[int] = 1