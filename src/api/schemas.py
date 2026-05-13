from typing import Optional, List, Dict
from pydantic import BaseModel, field_validator
import base64


class DetectBase64Request(BaseModel):
    image_base64: str

    @field_validator("image_base64")
    @classmethod
    def validate_base64(cls, v: str) -> str:
        # Strip optional data-URI prefix (e.g. "data:image/jpeg;base64,...")
        if "," in v:
            v = v.split(",", 1)[1]
        try:
            base64.b64decode(v, validate=True)
        except Exception:
            raise ValueError("image_base64 must be a valid base64-encoded string")
        return v


class DiseaseScore(BaseModel):
    disease: str
    confidence: float
    description: str


class DetectResponse(BaseModel):
    filename: Optional[str] = None
    disease: str
    confidence: float
    all_scores: Dict[str, float]
    is_healthy: bool
    processing_time_ms: float
    recommendations: List[str]


class DiseaseInfo(BaseModel):
    name: str
    label: str
    description: str
    symptoms: List[str]
    treatment: List[str]
    severity: str


class ModelInfo(BaseModel):
    model_name: str
    model_version: str
    base_architecture: str
    num_classes: int
    disease_labels: List[str]
    serving_endpoint: str
