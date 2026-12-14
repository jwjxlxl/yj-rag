from fastapi import APIRouter, Depends, Request

from app.core.dependencies import current_owner, get_container, response_with_id
from app.schemas.requests import PositiveID, QuestionRequest
from app.views.responses import AnswerView

router = APIRouter(tags=["questions"])


@router.post("/knowledge-bases/{kb_id}/questions", response_model=AnswerView)
def answer(
    kb_id: PositiveID,
    payload: QuestionRequest,
    request: Request,
    container=Depends(get_container),
    owner=Depends(current_owner),
):
    return response_with_id(
        request,
        container.qa.answer(
            owner,
            kb_id,
            payload.question,
            payload.top_n or container.settings.context_top_k,
            payload.document_ids,
        ),
    )
