from dataclasses import dataclass

import cv2
import numpy as np

from app.schemas.analysis import BoundingBox, Point


@dataclass
class RegionMask:
    name: str
    mask: np.ndarray
    bbox: BoundingBox | None
    confidence: float
    status: str
    message: str | None = None


class RegionService:
    def __init__(self, min_visibility: float) -> None:
        self.min_visibility = min_visibility

    @staticmethod
    def _distance(a: Point, b: Point) -> float:
        return float(np.hypot(a.x - b.x, a.y - b.y))

    @staticmethod
    def _bbox(mask: np.ndarray) -> BoundingBox | None:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return None
        return BoundingBox(
            x1=int(xs.min()), y1=int(ys.min()),
            x2=int(xs.max()), y2=int(ys.max()),
        )

    def _visible(self, *points: Point) -> tuple[bool, float]:
        values = [p.visibility for p in points]
        confidence = float(np.mean(values))
        return all(v >= self.min_visibility for v in values), confidence

    @staticmethod
    def _polygon(shape: tuple[int, int], points: list[Point]) -> np.ndarray:
        mask = np.zeros(shape, dtype=np.uint8)
        polygon = np.array([[p.x, p.y] for p in points], dtype=np.int32)
        cv2.fillPoly(mask, [polygon], 255)
        return mask

    @staticmethod
    def _capsule(
        shape: tuple[int, int],
        start: Point,
        end: Point,
        width: int,
    ) -> np.ndarray:
        mask = np.zeros(shape, dtype=np.uint8)
        width = max(width, 6)
        cv2.line(mask, (start.x, start.y), (end.x, end.y), 255, width)
        radius = max(3, width // 2)
        cv2.circle(mask, (start.x, start.y), radius, 255, -1)
        cv2.circle(mask, (end.x, end.y), radius, 255, -1)
        return mask

    @staticmethod
    def _ellipse(
        shape: tuple[int, int],
        center: tuple[int, int],
        axes: tuple[int, int],
    ) -> np.ndarray:
        mask = np.zeros(shape, dtype=np.uint8)
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        return mask

    def build(self, image_shape: tuple[int, int, int], lm: dict[str, Point]) -> list[RegionMask]:
        h, w = image_shape[:2]
        shape = (h, w)
        regions: list[RegionMask] = []

        def get(*names: str):
            return [lm.get(name) for name in names]

        def add_polygon(name: str, names: list[str]) -> None:
            points = get(*names)
            if any(p is None for p in points):
                regions.append(RegionMask(name, np.zeros(shape, np.uint8), None, 0, "not_visible"))
                return
            typed = [p for p in points if p is not None]
            valid, conf = self._visible(*typed)
            if not valid:
                regions.append(RegionMask(name, np.zeros(shape, np.uint8), None, conf, "not_visible"))
                return
            mask = self._polygon(shape, typed)
            regions.append(RegionMask(name, mask, self._bbox(mask), conf, "detected"))

        add_polygon("torso", ["left_shoulder", "right_shoulder", "right_hip", "left_hip"])

        limb_specs = [
            ("left_upper_arm", "left_shoulder", "left_elbow"),
            ("left_forearm", "left_elbow", "left_wrist"),
            ("right_upper_arm", "right_shoulder", "right_elbow"),
            ("right_forearm", "right_elbow", "right_wrist"),
            ("left_thigh", "left_hip", "left_knee"),
            ("left_lower_leg", "left_knee", "left_ankle"),
            ("right_thigh", "right_hip", "right_knee"),
            ("right_lower_leg", "right_knee", "right_ankle"),
        ]

        shoulders = get("left_shoulder", "right_shoulder")
        body_width = self._distance(*shoulders) if all(shoulders) else max(w * 0.15, 20)

        for name, a_name, b_name in limb_specs:
            a, b = get(a_name, b_name)
            if a is None or b is None:
                regions.append(RegionMask(name, np.zeros(shape, np.uint8), None, 0, "not_visible"))
                continue
            valid, conf = self._visible(a, b)
            if not valid:
                regions.append(RegionMask(name, np.zeros(shape, np.uint8), None, conf, "not_visible"))
                continue
            width_ratio = 0.20 if "thigh" in name else 0.14
            if "lower_leg" in name:
                width_ratio = 0.13
            mask = self._capsule(shape, a, b, int(body_width * width_ratio))
            regions.append(RegionMask(name, mask, self._bbox(mask), conf, "detected"))

        for side in ("left", "right"):
            wrist, index, pinky = get(f"{side}_wrist", f"{side}_index", f"{side}_pinky")
            if wrist is None or index is None or pinky is None:
                regions.append(RegionMask(f"{side}_hand", np.zeros(shape, np.uint8), None, 0, "not_visible"))
            else:
                valid, conf = self._visible(wrist, index, pinky)
                if valid:
                    center = (
                        int((wrist.x + index.x + pinky.x) / 3),
                        int((wrist.y + index.y + pinky.y) / 3),
                    )
                    size = max(int(self._distance(wrist, index) * 1.35), 8)
                    mask = self._ellipse(shape, center, (size, max(6, int(size * 0.75))))
                    regions.append(RegionMask(f"{side}_hand", mask, self._bbox(mask), conf, "detected"))
                else:
                    regions.append(RegionMask(f"{side}_hand", np.zeros(shape, np.uint8), None, conf, "not_visible"))

        for side in ("left", "right"):
            ankle, heel, toe = get(f"{side}_ankle", f"{side}_heel", f"{side}_foot_index")
            if ankle is None or heel is None or toe is None:
                regions.append(RegionMask(f"{side}_foot", np.zeros(shape, np.uint8), None, 0, "not_visible"))
            else:
                valid, conf = self._visible(ankle, heel, toe)
                if valid:
                    mask = self._polygon(shape, [ankle, heel, toe])
                    kernel = np.ones((9, 9), np.uint8)
                    mask = cv2.dilate(mask, kernel, iterations=2)
                    regions.append(RegionMask(f"{side}_foot", mask, self._bbox(mask), conf, "detected"))
                else:
                    regions.append(RegionMask(f"{side}_foot", np.zeros(shape, np.uint8), None, conf, "not_visible"))

        nose, le, re, ls, rs = get("nose", "left_ear", "right_ear", "left_shoulder", "right_shoulder")
        if all([nose, le, re, ls, rs]):
            typed = [nose, le, re, ls, rs]
            valid, conf = self._visible(*typed)
            if valid:
                ear_width = max(self._distance(le, re), body_width * 0.30)
                shoulder_y = int((ls.y + rs.y) / 2)
                center_y = int((nose.y + shoulder_y * 0.55) / 1.55)
                center = (nose.x, center_y)
                axes = (max(12, int(ear_width * 0.65)), max(18, int(abs(shoulder_y - nose.y) * 0.60)))
                mask = self._ellipse(shape, center, axes)
                regions.append(RegionMask("head", mask, self._bbox(mask), conf, "detected"))
            else:
                regions.append(RegionMask("head", np.zeros(shape, np.uint8), None, conf, "not_visible"))
        else:
            regions.append(RegionMask("head", np.zeros(shape, np.uint8), None, 0, "not_visible"))

        return regions
