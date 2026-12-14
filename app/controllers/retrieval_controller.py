from fastapi import APIRouter, Depends, Request

from app.core.dependencies import current_owner, get_container, response_with_id
from app.schemas.requests import PositiveID, RetrievalRequest
from app.views.responses import RetrievalView

router = APIRouter(tags=["retrieval"])


@router.post("/knowledge-bases/{kb_id}/retrievals", response_model=RetrievalView)
def retrieve(
    kb_id: PositiveID,
    payload: RetrievalRequest,
    request: Request,
    container=Depends(get_container),
    owner=Depends(current_owner),
):
    return response_with_id(
        request,
        container.retrieval.retrieve(
            owner,
            kb_id,
            payload.question,
            payload.top_n or container.settings.context_top_k,
            payload.document_ids,
            payload.mode,
        ),
    )
