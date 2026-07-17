import json
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from app.core.constants import ALLOWED_CONTENT_TYPES, ALLOWED_EXTENSIONS
from app.schemas.analysis import AnalysisResult

router = APIRouter(prefix="/api/v1", tags=["Analysis"])


def _safe_analysis_id(value: str) -> str:
    if not value.startswith("ANL-") or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-" for c in value):
        raise HTTPException(status_code=400, detail="Invalid analysis ID.")
    return value


@router.post("/analyze/image", response_model=AnalysisResult)
async def analyze_image(
    request: Request,
    file: UploadFile = File(...),
    use_mistral: bool = Form(False),
    draw_landmarks: bool = Form(True),
) -> AnalysisResult:
    settings = request.app.state.settings
    pipeline = request.app.state.pipeline

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Only JPG, JPEG, PNG and WEBP are supported.")
    if file.content_type and file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported image content type.")

    content = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail=f"Maximum upload size is {settings.max_upload_mb} MB.")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    array = np.frombuffer(content, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")

    try:
        return pipeline.analyze(
            image=image,
            source_file=file.filename or "uploaded_image",
            request_mistral=use_mistral,
            draw_landmarks=draw_landmarks,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Image analysis failed: {exc}") from exc


@router.get("/results/{analysis_id}", response_model=AnalysisResult)
def get_result(request: Request, analysis_id: str) -> AnalysisResult:
    analysis_id = _safe_analysis_id(analysis_id)
    path = request.app.state.pipeline.result_path(analysis_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Result not found.")
    return AnalysisResult.model_validate_json(path.read_text(encoding="utf-8"))


@router.get("/results/{analysis_id}/json")
def download_json(request: Request, analysis_id: str) -> FileResponse:
    analysis_id = _safe_analysis_id(analysis_id)
    path = request.app.state.pipeline.result_path(analysis_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Result not found.")
    return FileResponse(path, filename=path.name, media_type="application/json")


@router.get("/results/{analysis_id}/annotated")
def download_annotated(request: Request, analysis_id: str) -> FileResponse:
    analysis_id = _safe_analysis_id(analysis_id)
    path = request.app.state.pipeline.annotated_path(analysis_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Annotated image not found.")
    return FileResponse(path, filename=path.name, media_type="image/jpeg")
