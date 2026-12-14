from fastapi import APIRouter, Depends

from app.core.dependencies import get_container
from app.core.exceptions import DomainError

router = APIRouter(tags=["health"])


@router.get("/health/live")
def live():
    return {"status": "alive"}


@router.get("/health/ready")
def ready(container=Depends(get_container)):
    try:
        return container.ready()
    except Exception as exc:
        raise DomainError("SERVICE_NOT_READY", "依赖服务尚未就绪", 503, True) from exc
