from dataclasses import dataclass

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from app.schemas.analysis import ColorItem


PALETTE = [
    ("Black", "Black", (20, 20, 20)),
    ("White", "White", (245, 245, 245)),
    ("Gray", "Dark Gray", (80, 80, 80)),
    ("Gray", "Gray", (140, 140, 140)),
    ("Gray", "Light Gray", (200, 200, 200)),
    ("Red", "Red", (220, 35, 35)),
    ("Red", "Maroon", (105, 25, 35)),
    ("Orange", "Orange", (240, 130, 35)),
    ("Yellow", "Yellow", (235, 215, 50)),
    ("Green", "Green", (50, 155, 70)),
    ("Green", "Olive", (110, 120, 45)),
    ("Blue", "Blue", (45, 95, 210)),
    ("Blue", "Navy Blue", (25, 45, 95)),
    ("Blue", "Sky Blue", (100, 180, 235)),
    ("Cyan", "Cyan", (40, 190, 195)),
    ("Cyan", "Teal", (25, 125, 125)),
    ("Purple", "Purple", (130, 65, 170)),
    ("Pink", "Pink", (235, 130, 175)),
    ("Brown", "Brown", (120, 75, 45)),
    ("Brown", "Beige", (205, 185, 145)),
    ("White", "Cream", (245, 235, 205)),
]


@dataclass
class ColorAnalysis:
    dominant: ColorItem | None
    distribution: list[ColorItem]
    valid_pixel_count: int
    status: str
    message: str | None


class ColorService:
    def __init__(self, min_pixels: int, min_confidence: float) -> None:
        self.min_pixels = min_pixels
        self.min_confidence = min_confidence
        self._palette_lab = []
        for family, shade, rgb in PALETTE:
            rgb_arr = np.uint8([[list(rgb)]])
            lab = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2LAB)[0, 0].astype(float)
            self._palette_lab.append((family, shade, rgb, lab))

    @staticmethod
    def _erode(mask: np.ndarray) -> np.ndarray:
        area = int(np.count_nonzero(mask))
        if area < 800:
            return mask
        kernel_size = 3 if area < 5000 else 5
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        return cv2.erode(mask, kernel, iterations=1)

    @staticmethod
    def _normalise(image: np.ndarray) -> np.ndarray:
        image_float = image.astype(np.float32)
        means = image_float.reshape(-1, 3).mean(axis=0)
        gray_mean = float(means.mean())
        scale = gray_mean / np.maximum(means, 1.0)
        balanced = np.clip(image_float * scale, 0, 255).astype(np.uint8)

        lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        l = clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    def _match_palette(self, rgb: tuple[int, int, int]) -> tuple[str, str, float]:
        sample = np.uint8([[list(rgb)]])
        sample_lab = cv2.cvtColor(sample, cv2.COLOR_RGB2LAB)[0, 0].astype(float)
        distances = [
            float(np.linalg.norm(sample_lab - palette_lab))
            for _, _, _, palette_lab in self._palette_lab
        ]
        idx = int(np.argmin(distances))
        family, shade, _, _ = self._palette_lab[idx]
        distance = distances[idx]
        confidence = float(np.clip(1.0 - distance / 100.0, 0.0, 1.0))
        return family, shade, confidence

    def analyze(self, image: np.ndarray, mask: np.ndarray) -> ColorAnalysis:
        safe_mask = self._erode(mask)
        corrected = self._normalise(image)

        pixels_bgr = corrected[safe_mask > 0]
        if len(pixels_bgr) == 0:
            return ColorAnalysis(None, [], 0, "insufficient_pixels", "No pixels in region.")

        pixels_hsv = cv2.cvtColor(
            pixels_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV
        ).reshape(-1, 3)

        valid = (
            (pixels_hsv[:, 2] > 20)
            & (pixels_hsv[:, 2] < 248)
        )
        pixels_bgr = pixels_bgr[valid]

        if len(pixels_bgr) < self.min_pixels:
            return ColorAnalysis(
                None, [], int(len(pixels_bgr)),
                "insufficient_pixels",
                f"At least {self.min_pixels} reliable pixels are required.",
            )

        rng = np.random.default_rng(42)
        if len(pixels_bgr) > 6000:
            pixels_bgr = pixels_bgr[rng.choice(len(pixels_bgr), 6000, replace=False)]

        pixels_rgb = pixels_bgr[:, ::-1]
        unique_count = len(np.unique(pixels_rgb, axis=0))
        n_clusters = min(3, max(1, unique_count))

        model = MiniBatchKMeans(
            n_clusters=n_clusters,
            random_state=42,
            batch_size=512,
            n_init="auto",
        )
        labels = model.fit_predict(pixels_rgb.astype(np.float32))
        centers = np.clip(model.cluster_centers_, 0, 255).astype(np.uint8)
        counts = np.bincount(labels, minlength=n_clusters)
        order = np.argsort(counts)[::-1]

        merged: dict[str, dict] = {}
        for idx in order:
            rgb = tuple(int(x) for x in centers[idx])
            family, shade, confidence = self._match_palette(rgb)
            percentage = float(counts[idx] / counts.sum() * 100.0)

            hsv = cv2.cvtColor(
                np.uint8([[list(rgb)]]), cv2.COLOR_RGB2HSV
            )[0, 0].tolist()
            lab = cv2.cvtColor(
                np.uint8([[list(rgb)]]), cv2.COLOR_RGB2LAB
            )[0, 0].tolist()

            key = family
            if key not in merged:
                merged[key] = {
                    "family": family,
                    "shade": shade,
                    "rgb": list(rgb),
                    "hsv": [int(x) for x in hsv],
                    "lab": [int(x) for x in lab],
                    "percentage": 0.0,
                    "weighted_confidence": 0.0,
                }
            merged[key]["percentage"] += percentage
            merged[key]["weighted_confidence"] += confidence * percentage

        items: list[ColorItem] = []
        for value in merged.values():
            pct = value["percentage"]
            confidence = value["weighted_confidence"] / max(pct, 1e-6)
            items.append(ColorItem(
                family=value["family"],
                shade=value["shade"],
                rgb=value["rgb"],
                hsv=value["hsv"],
                lab=value["lab"],
                percentage=round(pct, 2),
                confidence=round(confidence, 3),
            ))

        items.sort(key=lambda x: x.percentage, reverse=True)
        dominant = items[0] if items else None
        if dominant is None:
            return ColorAnalysis(None, [], len(pixels_bgr), "unknown", "No stable color cluster.")

        if dominant.confidence < self.min_confidence:
            return ColorAnalysis(
                None, items, len(pixels_bgr), "low_confidence",
                "Color is too close to multiple palette categories.",
            )

        return ColorAnalysis(dominant, items, len(pixels_bgr), "detected", None)
