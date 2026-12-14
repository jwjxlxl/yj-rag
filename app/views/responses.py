from pydantic import BaseModel, ConfigDict, Field


class ResponseModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class KnowledgeBaseView(ResponseModel):
    id: str
    name: str
    request_id: str


class DocumentView(ResponseModel):
    document_id: str
    kb_id: str
    file_name: str
    status: str
    active_version_id: str | None = None
    document_version_id: str | None = None
    stage: str | None = None
    error_code: str | None = None
    raw_chunk_count: int = 0
    unique_chunk_count: int = 0
    duplicate_chunk_count: int = 0
    chunk_count: int = 0
    request_id: str = ""


class UploadView(DocumentView):
    reused: bool
    elapsed_ms: int
    warnings: list[str] = Field(default_factory=list)


class DocumentListView(ResponseModel):
    items: list[DocumentView]
    offset: int
    limit: int
    request_status: str | None = None
    request_id: str


class LocationView(ResponseModel):
    heading: str = ""
    page_start: int = 0
    page_end: int = 0
    source_start: int = 0
    source_end: int = 0
    occurrence_index: int = 0
    location_index: int = 0


class SourceView(ResponseModel):
    chunk_key: str
    document_id: str
    document_version_id: str
    file_name: str
    heading: str = ""
    page_start: int = 0
    page_end: int = 0
    locations: list[LocationView] = Field(default_factory=list)


class RetrievalHitView(SourceView):
    text: str
    rank: int
    score: float
    score_type: str


class RetrievalView(ResponseModel):
    items: list[RetrievalHitView]
    returned_count: int
    search_mode: str
    elapsed_ms: int
    request_id: str


class CitationView(SourceView):
    citation_id: int
    excerpt: str


class AnswerView(ResponseModel):
    answer: str
    citations: list[CitationView]
    insufficient_evidence: bool
    model: str
    usage: dict = Field(default_factory=dict)
    elapsed_ms: int
    retrieval_ms: int | None = None
    request_id: str
