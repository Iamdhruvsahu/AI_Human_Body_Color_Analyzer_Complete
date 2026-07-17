from typing import Any, Literal

from pydantic import BaseModel, Field


class Point(BaseModel):
    x: int
    y: int
    visibility: float = 0.0


class BoundingBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class ColorItem(BaseModel):
    family: str
    shade: str
    rgb: list[int]
    hsv: list[int]
    lab: list[int]
    percentage: float
    confidence: float


class BodyPartResult(BaseModel):
    name: str
    status: Literal[
        "detected", "unknown", "not_visible",
        "insufficient_pixels", "low_confidence"
    ]
    bounding_box: BoundingBox | None = None
    region_confidence: float = 0.0
    dominant_color: ColorItem | None = None
    color_distribution: list[ColorItem] = Field(default_factory=list)
    valid_pixel_count: int = 0
    message: str | None = None


class QualityResult(BaseModel):
    processable: bool
    quality_score: float
    blur_score: float
    blur_status: str
    mean_brightness: float
    lighting: str
    resolution: list[int]
    warnings: list[str] = Field(default_factory=list)


class AnalysisResult(BaseModel):
    analysis_id: str
    status: str
    source_file: str
    created_at: str
    processing_time_ms: float
    quality: QualityResult
    person_detected: bool
    person_confidence: float
    landmarks: dict[str, Point] = Field(default_factory=dict)
    body_parts: list[BodyPartResult] = Field(default_factory=list)
    explanation: str
    explanation_source: str
    annotated_image_url: str | None = None
    json_url: str | None = None
    warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
