"""跨模块数据契约，不依赖 ORM 或 Web 框架。"""

from dataclasses import asdict, dataclass, field
import hashlib
import json


@dataclass
class SourceLocation:
    heading: str = ""
    page_start: int = 0
    page_end: int = 0
    source_start: int = 0
    source_end: int = 0


@dataclass
class TextSegment:
    text: str
    heading: str = ""
    page_start: int = 0
    page_end: int = 0
    source_start: int = 0
    source_end: int = 0


@dataclass
class ParsedDocument:
    segments: list[TextSegment]
    warnings: list[str] = field(default_factory=list)


@dataclass
class TextChunk:
    index: int
    text: str
    embedding_text: str
    content_hash: str
    locations: list[SourceLocation]
    unit_count: int


@dataclass(frozen=True)
class EmbeddingProfile:
    provider: str
    model: str
    dimensions: int
    revision: str = "v1"
    document_prefix: str = ""
    query_prefix: str = ""
    normalize: bool = False

    @property
    def fingerprint(self) -> str:
        data = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(data.encode()).hexdigest()


@dataclass(frozen=True)
class SearchScope:
    kb_id: int
    version_ids: list[int]


@dataclass
class SearchHit:
    chunk_key: str
    document_id: int
    document_version_id: int
    text: str
    file_name: str = ""
    heading: str = ""
    page_start: int = 0
    page_end: int = 0
    score: float = 0.0
    score_type: str = "rrf"


@dataclass
class ChatResult:
    answer: str
    citation_ids: list[int]
    insufficient_evidence: bool
    usage: dict = field(default_factory=dict)
