import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from app.core.config import Settings
from app.schemas.analysis import AnalysisResult, BodyPartResult
from app.services.annotation_service import AnnotationService
from app.services.color_service import ColorService
from app.services.explanation_service import ExplanationService
from app.services.pose_service import PoseService
from app.services.quality_service import QualityService
from app.services.region_service import RegionService


class AnalysisPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.quality_service = QualityService(settings)
        self.pose_service = PoseService()
        self.region_service = RegionService(settings.min_landmark_visibility)
        self.color_service = ColorService(
            settings.min_valid_pixels,
            settings.min_color_confidence,
        )
        self.explanation_service = ExplanationService(settings)
        self.annotation_service = AnnotationService()

    def analyze(
        self,
        image: np.ndarray,
        source_file: str,
        request_mistral: bool,
        draw_landmarks: bool,
    ) -> AnalysisResult:
        started = time.perf_counter()
        analysis_id = f"ANL-{datetime.now():%Y%m%d}-{uuid.uuid4().hex[:8].upper()}"
        quality = self.quality_service.analyze(image)

        pose = self.pose_service.detect(image)
        body_parts: list[BodyPartResult] = []
        regions = []

        if pose.detected:
            regions = self.region_service.build(image.shape, pose.landmarks)
            for region in regions:
                if region.status != "detected" or region.bbox is None:
                    body_parts.append(BodyPartResult(
                        name=region.name,
                        status="not_visible",
                        bounding_box=region.bbox,
                        region_confidence=round(region.confidence, 3),
                        message="Required landmarks are not reliably visible.",
                    ))
                    continue

                color = self.color_service.analyze(image, region.mask)
                body_parts.append(BodyPartResult(
                    name=region.name,
                    status=color.status,
                    bounding_box=region.bbox,
                    region_confidence=round(region.confidence, 3),
                    dominant_color=color.dominant,
                    color_distribution=color.distribution,
                    valid_pixel_count=color.valid_pixel_count,
                    message=color.message,
                ))

        explanation, explanation_source = self.explanation_service.explain(
            quality=quality,
            person_detected=pose.detected,
            body_parts=body_parts,
            request_mistral=request_mistral,
        )

        annotated_name = f"{analysis_id}.jpg"
        annotated_path = self.settings.outputs_dir / annotated_name
        annotated = self.annotation_service.draw(
            image=image,
            regions=regions,
            results=body_parts,
            landmarks=pose.raw_landmarks,
            draw_landmarks=draw_landmarks,
        )
        if not cv2.imwrite(str(annotated_path), annotated):
            raise RuntimeError("Failed to save annotated image.")

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        result = AnalysisResult(
            analysis_id=analysis_id,
            status="completed" if pose.detected else "no_person_detected",
            source_file=source_file,
            created_at=datetime.now(timezone.utc).isoformat(),
            processing_time_ms=elapsed_ms,
            quality=quality,
            person_detected=pose.detected,
            person_confidence=pose.confidence,
            landmarks=pose.landmarks,
            body_parts=body_parts,
            explanation=explanation,
            explanation_source=explanation_source,
            annotated_image_url=f"/api/v1/results/{analysis_id}/annotated",
            json_url=f"/api/v1/results/{analysis_id}/json",
            warnings=quality.warnings,
            metadata={
                "pipeline": "training_free_pose_color_v1",
                "mistral_requested": request_mistral,
                "accuracy_note": (
                    "No real-world computer-vision pipeline can guarantee 100% accuracy. "
                    "Uncertain regions are rejected instead of guessed."
                ),
            },
        )

        json_path = self.settings.results_dir / f"{analysis_id}.json"
        json_path.write_text(
            json.dumps(result.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return result

    def result_path(self, analysis_id: str) -> Path:
        return self.settings.results_dir / f"{analysis_id}.json"

    def annotated_path(self, analysis_id: str) -> Path:
        return self.settings.outputs_dir / f"{analysis_id}.jpg"
