from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Header, Request, Response, UploadFile

from app.core.dependencies import current_owner, get_container, response_with_id
from app.schemas.requests import PositiveID
from app.views.responses import UploadView

router = APIRouter(tags=["documents"])


@router.post("/knowledge-bases/{kb_id}/documents", response_model=UploadView, status_code=201)
def upload_document(
    kb_id: PositiveID,
    request: Request,
    response: Response,
    file: Annotated[UploadFile, File()],
    idempotency_key: Annotated[
        str | None, Header(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")
    ] = None,
    container=Depends(get_container),
    owner=Depends(current_owner),
):
    key = idempotency_key or uuid4().hex
    response.headers["Idempotency-Key"] = key
    result = container.upload.upload(owner, kb_id, file, key)
    response.status_code = 200 if result["reused"] else 201
    return response_with_id(request, result)
