import numpy as np

from app.core.config import Settings
from app.services.quality_service import QualityService


def test_quality_service_returns_valid_schema():
    image = np.full((720, 1280, 3), 128, dtype=np.uint8)
    result = QualityService(Settings()).analyze(image)
    assert result.processable is True
    assert result.resolution == [1280, 720]
    assert 0 <= result.quality_score <= 1
