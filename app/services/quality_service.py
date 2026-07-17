import cv2
import numpy as np

from app.core.config import Settings
from app.schemas.analysis import QualityResult


class QualityService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def analyze(self, image: np.ndarray) -> QualityResult:
        height, width = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_brightness = float(gray.mean())

        warnings: list[str] = []
        blur_status = "sharp"
        if blur_score < self.settings.blur_warning_threshold:
            blur_status = "blurred"
            warnings.append("Image appears blurred; body-part and color accuracy may decrease.")

        if mean_brightness < self.settings.dark_brightness_threshold:
            lighting = "too_dark"
            warnings.append("Image is too dark.")
        elif mean_brightness > self.settings.bright_brightness_threshold:
            lighting = "overexposed"
            warnings.append("Image appears overexposed.")
        else:
            lighting = "normal"

        if min(height, width) < 480:
            warnings.append("Low image resolution; use at least 720p for better results.")

        blur_component = min(1.0, blur_score / max(self.settings.blur_warning_threshold * 2.0, 1.0))
        brightness_component = max(0.0, 1.0 - abs(mean_brightness - 128.0) / 128.0)
        resolution_component = min(1.0, min(height, width) / 720.0)
        quality_score = round(
            0.40 * blur_component
            + 0.35 * brightness_component
            + 0.25 * resolution_component,
            3,
        )

        processable = (
            image.size > 0
            and height >= 240
            and width >= 240
            and mean_brightness > 15
            and mean_brightness < 248
        )

        return QualityResult(
            processable=processable,
            quality_score=quality_score,
            blur_score=round(blur_score, 2),
            blur_status=blur_status,
            mean_brightness=round(mean_brightness, 2),
            lighting=lighting,
            resolution=[width, height],
            warnings=warnings,
        )
