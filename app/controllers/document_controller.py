from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import FileResponse

from app.core.dependencies import current_owner, get_container, response_with_id
from app.schemas.requests import PositiveID
from app.views.responses import DocumentListView, DocumentView

router = APIRouter(tags=["documents"])


@router.get("/knowledge-bases/{kb_id}/documents", response_model=DocumentListView)
def list_documents(
    kb_id: PositiveID,
    request: Request,
    offset: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    status: str | None = None,
    idempotency_key: str | None = Query(None, max_length=128),
    container=Depends(get_container),
    owner=Depends(current_owner),
):
    return response_with_id(
        request, container.repository.list_documents(kb_id, owner, offset, limit, status, idempotency_key)
    )


@router.get("/knowledge-bases/{kb_id}/documents/{document_id}", response_model=DocumentView)
def document_detail(
    kb_id: PositiveID,
    document_id: PositiveID,
    request: Request,
    container=Depends(get_container),
    owner=Depends(current_owner),
):
    return response_with_id(request, container.repository.detail(kb_id, owner, document_id))


@router.get("/knowledge-bases/{kb_id}/documents/{document_id}/source")
def document_source(
    kb_id: PositiveID,
    document_id: PositiveID,
    version_id: PositiveID | None = None,
    container=Depends(get_container),
    owner=Depends(current_owner),
):
    path, name = container.documents.source(owner, kb_id, document_id, version_id)
    return FileResponse(path, filename=name, content_disposition_type="attachment")


@router.delete("/knowledge-bases/{kb_id}/documents/{document_id}", status_code=204)
def delete_document(
    kb_id: PositiveID, document_id: PositiveID, container=Depends(get_container), owner=Depends(current_owner)
):
    container.documents.delete(owner, kb_id, document_id)
    return Response(status_code=204)
