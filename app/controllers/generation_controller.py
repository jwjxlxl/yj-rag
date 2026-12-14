from fastapi import APIRouter, Depends, Request

from app.core.dependencies import current_owner, get_container, response_with_id
from app.schemas.requests import GenerationRequest, PositiveID
from app.views.responses import AnswerView

router = APIRouter(tags=["answers"])


@router.post("/knowledge-bases/{kb_id}/answers", response_model=AnswerView)
def generate(
    kb_id: PositiveID,
    payload: GenerationRequest,
    request: Request,
    container=Depends(get_container),
    owner=Depends(current_owner),
):
    return response_with_id(
        request, container.generation.generate(owner, kb_id, payload.question, payload.chunk_keys)
    )
