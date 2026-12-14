"""MySQL 元数据模型；SQLite 类型变体仅用于隔离的服务层测试。"""

from datetime import datetime, timezone

from sqlalchemy import BigInteger, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.mysql import LONGTEXT, VARCHAR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


ID = BigInteger().with_variant(Integer, "sqlite")
BODY = Text().with_variant(LONGTEXT, "mysql")
KEY = String(128).with_variant(VARCHAR(128, collation="utf8mb4_bin"), "mysql")


class Base(DeclarativeBase):
    pass


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class KnowledgeBase(TimestampMixin, Base):
    __tablename__ = "knowledge_bases"
    id: Mapped[int] = mapped_column(ID, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200))
    owner_id: Mapped[int] = mapped_column(ID, index=True)


class Document(TimestampMixin, Base):
    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("kb_id", "dedupe_key", name="uq_document_dedupe"),)
    id: Mapped[int] = mapped_column(ID, primary_key=True, autoincrement=True)
    kb_id: Mapped[int] = mapped_column(ForeignKey("knowledge_bases.id"), index=True)
    file_name: Mapped[str] = mapped_column(String(255))
    dedupe_key: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # 通过发布事务维护指针，避免 documents / versions 的循环外键。
    active_version_id: Mapped[int | None] = mapped_column(ID, nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(24), default="processing", index=True)


class DocumentVersion(TimestampMixin, Base):
    __tablename__ = "document_versions"
    __table_args__ = (UniqueConstraint("document_id", "version_no", name="uq_document_version"),)
    id: Mapped[int] = mapped_column(ID, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id"), index=True)
    version_no: Mapped[int] = mapped_column(Integer)
    file_hash: Mapped[str] = mapped_column(String(64))
    file_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    pipeline_fingerprint: Mapped[str] = mapped_column(String(64))
    embedding_fingerprint: Mapped[str] = mapped_column(String(64))
    embedding_model: Mapped[str] = mapped_column(String(512))
    embedding_dimensions: Mapped[int] = mapped_column(Integer)
    collection_name: Mapped[str] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(24), default="processing", index=True)
    stage: Mapped[str] = mapped_column(String(24), default="parsing")
    raw_chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    unique_chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    duplicate_chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    error_code: Mapped[str | None] = mapped_column(String(80), nullable=True)


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_version_id", "content_hash", name="uq_chunk_content"),
        UniqueConstraint("document_version_id", "chunk_index", name="uq_chunk_index"),
    )
    id: Mapped[int] = mapped_column(ID, primary_key=True, autoincrement=True)
    document_version_id: Mapped[int] = mapped_column(ForeignKey("document_versions.id"), index=True)
    chunk_key: Mapped[str] = mapped_column(String(64), unique=True)
    content_hash: Mapped[str] = mapped_column(String(64))
    chunk_index: Mapped[int] = mapped_column(Integer)
    milvus_id: Mapped[int] = mapped_column(BigInteger)
    text: Mapped[str] = mapped_column(BODY)
    unit_count: Mapped[int] = mapped_column(Integer)


class ChunkOccurrence(Base):
    __tablename__ = "document_chunk_occurrences"
    __table_args__ = (
        UniqueConstraint(
            "document_version_id", "occurrence_index", "location_index", name="uq_chunk_occurrence"
        ),
    )
    id: Mapped[int] = mapped_column(ID, primary_key=True, autoincrement=True)
    chunk_id: Mapped[int] = mapped_column(ForeignKey("document_chunks.id"), index=True)
    document_version_id: Mapped[int] = mapped_column(ForeignKey("document_versions.id"), index=True)
    occurrence_index: Mapped[int] = mapped_column(Integer)
    location_index: Mapped[int] = mapped_column(Integer, default=0)
    heading: Mapped[str] = mapped_column(String(2048), default="")
    page_start: Mapped[int] = mapped_column(Integer, default=0)
    page_end: Mapped[int] = mapped_column(Integer, default=0)
    source_start: Mapped[int] = mapped_column(Integer, default=0)
    source_end: Mapped[int] = mapped_column(Integer, default=0)


class IngestionRequest(TimestampMixin, Base):
    __tablename__ = "ingestion_requests"
    __table_args__ = (UniqueConstraint("kb_id", "idempotency_key", name="uq_ingestion_key"),)
    id: Mapped[int] = mapped_column(ID, primary_key=True, autoincrement=True)
    kb_id: Mapped[int] = mapped_column(ForeignKey("knowledge_bases.id"))
    idempotency_key: Mapped[str] = mapped_column(KEY)
    request_fingerprint: Mapped[str] = mapped_column(String(64))
    document_id: Mapped[int | None] = mapped_column(ForeignKey("documents.id"), nullable=True)
    document_version_id: Mapped[int | None] = mapped_column(ForeignKey("document_versions.id"), nullable=True)
    result_status: Mapped[str] = mapped_column(String(24), default="processing")
    response_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
