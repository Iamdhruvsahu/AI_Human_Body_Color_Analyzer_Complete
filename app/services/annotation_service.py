import cv2
import numpy as np

from app.core.constants import POSE_CONNECTIONS
from app.schemas.analysis import BodyPartResult, Point
from app.services.region_service import RegionMask


class AnnotationService:
    @staticmethod
    def draw(
        image: np.ndarray,
        regions: list[RegionMask],
        results: list[BodyPartResult],
        landmarks: list[Point],
        draw_landmarks: bool,
    ) -> np.ndarray:
        output = image.copy()
        overlay = image.copy()
        result_by_name = {item.name: item for item in results}

        for region in regions:
            result = result_by_name.get(region.name)
            if result is None or region.status != "detected":
                continue

            overlay[region.mask > 0] = (
                overlay[region.mask > 0] * 0.55
                + np.array([255, 255, 255]) * 0.45
            ).astype(np.uint8)

            if region.bbox:
                label = region.name.replace("_", " ")
                if result.dominant_color:
                    label += f": {result.dominant_color.shade}"
                cv2.rectangle(
                    output,
                    (region.bbox.x1, region.bbox.y1),
                    (region.bbox.x2, region.bbox.y2),
                    (255, 255, 255),
                    1,
                )
                cv2.putText(
                    output,
                    label,
                    (region.bbox.x1, max(18, region.bbox.y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        output = cv2.addWeighted(overlay, 0.35, output, 0.65, 0)

        if draw_landmarks and landmarks:
            for a, b in POSE_CONNECTIONS:
                if a < len(landmarks) and b < len(landmarks):
                    pa, pb = landmarks[a], landmarks[b]
                    if pa.visibility > 0.5 and pb.visibility > 0.5:
                        cv2.line(output, (pa.x, pa.y), (pb.x, pb.y), (0, 255, 0), 2)
            for point in landmarks:
                if point.visibility > 0.5:
                    cv2.circle(output, (point.x, point.y), 3, (0, 0, 255), -1)

        return output
