import numpy as np

from app.services.color_service import ColorService


def test_blue_region_is_classified_as_blue():
    image = np.zeros((300, 300, 3), dtype=np.uint8)
    image[:] = (200, 80, 30)  # BGR: blue-dominant
    mask = np.full((300, 300), 255, dtype=np.uint8)

    result = ColorService(min_pixels=100, min_confidence=0.3).analyze(image, mask)
    assert result.status == "detected"
    assert result.dominant is not None
    assert result.dominant.family in {"Blue", "Cyan"}
