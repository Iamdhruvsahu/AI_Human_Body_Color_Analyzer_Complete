from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "AI Human Body-Part and Color Analyzer"
    host: str = "127.0.0.1"
    port: int = 8000
    debug: bool = True
    max_upload_mb: int = 15

    use_mistral: bool = False
    mistral_api_key: str = ""
    mistral_model: str = "mistral-small-latest"

    min_landmark_visibility: float = 0.55
    min_valid_pixels: int = 250
    min_color_confidence: float = 0.58
    min_person_height_ratio: float = 0.30
    blur_warning_threshold: float = 70.0
    dark_brightness_threshold: float = 45.0
    bright_brightness_threshold: float = 220.0

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    @property
    def uploads_dir(self) -> Path:
        path = self.project_root / "data" / "uploads"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def outputs_dir(self) -> Path:
        path = self.project_root / "data" / "outputs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def results_dir(self) -> Path:
        path = self.project_root / "data" / "results"
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache
def get_settings() -> Settings:
    return Settings()
