from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from app.core.constants import LANDMARK_NAMES
from app.schemas.analysis import Point


@dataclass
class PoseOutput:
    detected: bool
    confidence: float
    landmarks: dict[str, Point]
    raw_landmarks: list[Point]


class PoseService:
    def __init__(self) -> None:
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=2,
            smooth_landmarks=False,
            enable_segmentation=True,
            min_detection_confidence=0.50,
            min_tracking_confidence=0.50,
        )

    def detect(self, image: np.ndarray) -> PoseOutput:
        height, width = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self._pose.process(rgb)

        if not result.pose_landmarks:
            return PoseOutput(False, 0.0, {}, [])

        points: list[Point] = []
        named: dict[str, Point] = {}

        for idx, landmark in enumerate(result.pose_landmarks.landmark):
            point = Point(
                x=int(np.clip(landmark.x * width, 0, width - 1)),
                y=int(np.clip(landmark.y * height, 0, height - 1)),
                visibility=float(np.clip(landmark.visibility, 0.0, 1.0)),
            )
            points.append(point)
            if idx in LANDMARK_NAMES:
                named[LANDMARK_NAMES[idx]] = point

        important = [11, 12, 23, 24, 25, 26]
        confidence = float(np.mean([points[i].visibility for i in important]))
        return PoseOutput(True, round(confidence, 3), named, points)

    def close(self) -> None:
        self._pose.close()
