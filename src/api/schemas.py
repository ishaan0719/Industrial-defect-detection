from pydantic import BaseModel
from typing import List, Optional, Dict

class DetectionItem(BaseModel):
    label: str
    confidence: float
    bbox: List[float]

class ClassificationItem(BaseModel):
    label: str
    confidence: float

class LatencyBreakdown(BaseModel):
    classification_ms: float
    detection_ms: float
    gradcam_ms: float
    total_ms: float

class PredictResponse(BaseModel):
    status: str
    classification: ClassificationItem
    detections: List[DetectionItem]
    gradcam_path: Optional[str] = None
    annotated_image_path: Optional[str] = None
    processing_time_ms: float
    latency_breakdown: LatencyBreakdown

class HealthResponse(BaseModel):
    status: str
    device: str
    classifier_loaded: bool
    detector_loaded: bool

class ModelInfoResponse(BaseModel):
    classifier_path: str
    detector_path: str
    classifier_threshold: float
    detector_threshold: float
    iou_threshold: float
    device: str
