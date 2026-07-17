from fastapi import APIRouter

router = APIRouter(prefix="/api/v1", tags=["Health"])


@router.get("/health")
def health() -> dict:
    return {
        "status": "healthy",
        "service": "human-body-color-analyzer",
        "core_pipeline_requires_paid_api": False,
    }
