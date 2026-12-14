from fastapi import APIRouter, Depends, Request

from app.core.dependencies import current_owner, get_container, response_with_id
from app.schemas.requests import KnowledgeBaseCreate
from app.views.responses import KnowledgeBaseView

router = APIRouter(tags=["knowledge-bases"])


@router.post("/knowledge-bases", status_code=201, response_model=KnowledgeBaseView)
def create_knowledge_base(
    payload: KnowledgeBaseCreate,
    request: Request,
    container=Depends(get_container),
    owner=Depends(current_owner),
):
    return response_with_id(request, container.repository.create_kb(payload.name, owner))
