"""以短事务维护上传幂等、版本发布和授权范围。"""

from dataclasses import asdict, dataclass
from datetime import timedelta
from functools import wraps
import hashlib
import time

from sqlalchemy import and_, delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError

from app.core.exceptions import DomainError
from app.models.domain import EmbeddingProfile
from app.models.entities import (
    ChunkOccurrence,
    Document,
    DocumentChunk,
    DocumentVersion,
    IngestionRequest,
    KnowledgeBase,
    utcnow,
)


@dataclass
class Reservation:
    document_id: int
    version_id: int
    reused: bool


class ReservationRace(Exception):
    pass


def retry_transaction(method):
    """仅重试已明确回滚的 MySQL 死锁/锁等待事务，连接中断不在此重试。"""

    @wraps(method)
    def wrapped(*args, **kwargs):
        for attempt in range(3):
            try:
                return method(*args, **kwargs)
            except OperationalError as exc:
                code = getattr(exc.orig, "args", (None,))[0]
                if code not in (1205, 1213):
                    raise
                if attempt == 2:
                    raise DomainError("DATABASE_BUSY", "数据库并发冲突，请稍后重试", 409, True) from exc
                time.sleep(0.01 * (attempt + 1))

    return wrapped


class DocumentRepository:
    def __init__(self, session_factory):
        self.sessions = session_factory

    @staticmethod
    def _kb(session, kb_id: int, owner_id: int):
        kb = session.get(KnowledgeBase, kb_id)
        if kb is None or kb.owner_id != owner_id:
            raise DomainError("KNOWLEDGE_BASE_NOT_FOUND", "知识库不存在或不可访问", 404)
        return kb

    def require_kb(self, kb_id, owner_id):
        with self.sessions() as session:
            self._kb(session, kb_id, owner_id)

    def create_kb(self, name, owner_id):
        with self.sessions.begin() as session:
            kb = KnowledgeBase(name=name, owner_id=owner_id)
            session.add(kb)
            session.flush()
            return {"id": str(kb.id), "name": kb.name}

    def reserve(
        self,
        *,
        kb_id,
        owner_id,
        file_name,
        file_hash,
        pipeline,
        profile: EmbeddingProfile,
        collection_name,
        idempotency_key,
    ):
        """唯一约束处理并发首写；请求映射在返回 processing 前也会提交。"""
        for attempt in range(2):
            try:
                return self._reserve(
                    kb_id, owner_id, file_name, file_hash, pipeline, profile, collection_name, idempotency_key
                )
            except (IntegrityError, ReservationRace) as exc:
                if attempt:
                    raise DomainError(
                        "DOCUMENT_PROCESSING", "存在并发上传，请查询状态后重试", 409, True
                    ) from exc

    @retry_transaction
    def _reserve(self, kb_id, owner_id, name, digest, pipeline, profile, collection, key):
        pending = False
        request_hash = hashlib.sha256(f"{kb_id}:{digest}".encode()).hexdigest()
        dedupe = hashlib.sha256(f"{kb_id}:{digest}:{pipeline}".encode()).hexdigest()
        with self.sessions.begin() as session:
            self._kb(session, kb_id, owner_id)
            # 请求记录先无锁定位文档，之后统一按 doc -> version -> request 加锁。
            observed = session.scalar(
                select(IngestionRequest).where(
                    IngestionRequest.kb_id == kb_id, IngestionRequest.idempotency_key == key
                )
            )
            if observed and observed.request_fingerprint != request_hash:
                raise DomainError("IDEMPOTENCY_CONFLICT", "同一幂等键不能对应不同文件", 409)
            if observed and observed.document_id:
                doc = session.get(Document, observed.document_id, with_for_update=True)
            else:
                doc = session.scalar(
                    select(Document)
                    .where(Document.kb_id == kb_id, Document.dedupe_key == dedupe)
                    .with_for_update()
                )
            if doc is None:
                doc = Document(kb_id=kb_id, file_name=name, dedupe_key=dedupe)
                session.add(doc)
                session.flush()
                is_new = True
            else:
                is_new = False
            if doc.status in ("deleting", "deleted"):
                raise DomainError("DOCUMENT_DELETED", "文档正在删除或已删除", 410)
            req = session.scalar(
                select(IngestionRequest)
                .where(IngestionRequest.kb_id == kb_id, IngestionRequest.idempotency_key == key)
                .with_for_update()
                .execution_options(populate_existing=True)
            )
            if req and req.request_fingerprint != request_hash:
                raise DomainError("IDEMPOTENCY_CONFLICT", "同一幂等键不能对应不同文件", 409)
            if req and req.document_id and req.document_id != doc.id:
                raise ReservationRace()
            if req is None:
                req = IngestionRequest(
                    kb_id=kb_id, idempotency_key=key, request_fingerprint=request_hash, document_id=doc.id
                )
                session.add(req)
            if doc.status == "ready" and doc.active_version_id:
                req.document_version_id = doc.active_version_id
                req.result_status = "completed"
                req.response_code = 200
                result = Reservation(doc.id, doc.active_version_id, True)
            elif not is_new and doc.status == "processing":
                version = session.scalar(
                    select(DocumentVersion)
                    .where(DocumentVersion.document_id == doc.id)
                    .order_by(DocumentVersion.version_no.desc())
                    .limit(1)
                )
                req.document_version_id = version.id if version else None
                req.result_status = "processing"
                req.response_code = 409
                result = Reservation(doc.id, version.id if version else 0, False)
                pending = True
            else:
                previous = (
                    session.scalar(
                        select(func.max(DocumentVersion.version_no)).where(
                            DocumentVersion.document_id == doc.id
                        )
                    )
                    or 0
                )
                version = DocumentVersion(
                    document_id=doc.id,
                    version_no=previous + 1,
                    file_hash=digest,
                    pipeline_fingerprint=pipeline,
                    embedding_fingerprint=profile.fingerprint,
                    embedding_model=profile.model,
                    embedding_dimensions=profile.dimensions,
                    collection_name=collection,
                )
                session.add(version)
                session.flush()
                doc.status = "processing"
                doc.dedupe_key = dedupe
                req.document_version_id = version.id
                req.result_status = "processing"
                req.response_code = None
                result = Reservation(doc.id, version.id, False)
        if pending:
            raise DomainError(
                "DOCUMENT_PROCESSING",
                "文档正在处理，请查询处理结果",
                409,
                True,
                {"document_id": str(result.document_id)},
            )
        return result

    @staticmethod
    def _processing(session, version_id):
        version = session.get(DocumentVersion, version_id)
        if version is None:
            raise DomainError("VERSION_NOT_FOUND", "文档版本不存在", 404)
        doc = session.get(Document, version.document_id, with_for_update=True)
        version = session.get(DocumentVersion, version_id, with_for_update=True, populate_existing=True)
        if version.status != "processing" or doc.status != "processing":
            raise DomainError("VERSION_NOT_PROCESSING", "版本已取消或不允许继续发布", 409)
        return version, doc

    @retry_transaction
    def stage(self, version_id, stage, file_path=None):
        with self.sessions.begin() as session:
            version, _ = self._processing(session, version_id)
            version.stage = stage
            if file_path is not None:
                version.file_path = str(file_path)

    @retry_transaction
    def save_chunks(self, version_id, unique_chunks, milvus_ids, raw_count):
        if len(unique_chunks) != len(milvus_ids):
            raise DomainError("MILVUS_WRITE_INVALID", "向量主键与片段数量不匹配", 502)
        with self.sessions.begin() as session:
            version, _ = self._processing(session, version_id)
            for item, milvus_id in zip(unique_chunks, milvus_ids, strict=True):
                chunk = item.chunk
                record = DocumentChunk(
                    document_version_id=version_id,
                    chunk_key=item.chunk_key,
                    content_hash=chunk.content_hash,
                    chunk_index=chunk.index,
                    milvus_id=milvus_id,
                    text=chunk.text,
                    unit_count=chunk.unit_count,
                )
                session.add(record)
                session.flush()
                for index, location_index, location in item.occurrences:
                    session.add(
                        ChunkOccurrence(
                            chunk_id=record.id,
                            document_version_id=version_id,
                            occurrence_index=index,
                            location_index=location_index,
                            **asdict(location),
                        )
                    )
            version.raw_chunk_count = raw_count
            version.unique_chunk_count = len(unique_chunks)
            version.duplicate_chunk_count = raw_count - len(unique_chunks)
            version.stage = "publishing"

    @retry_transaction
    def publish(self, version_id):
        with self.sessions.begin() as session:
            version, doc = self._processing(session, version_id)
            count = session.scalar(
                select(func.count())
                .select_from(DocumentChunk)
                .where(DocumentChunk.document_version_id == version_id)
            )
            if count != version.unique_chunk_count or not count or not version.file_path:
                raise DomainError("PUBLICATION_INCOMPLETE", "片段或原文件尚未完整保存", 409)
            if doc.active_version_id:
                old = session.get(DocumentVersion, doc.active_version_id)
                old.status = "retired"
            version.status = "ready"
            version.stage = "ready"
            doc.status = "ready"
            doc.active_version_id = version_id
            session.execute(
                update(IngestionRequest)
                .where(IngestionRequest.document_version_id == version_id)
                .values(result_status="completed", response_code=201)
            )

    def publication_state(self, version_id):
        """提交结果未知时只读取事实；数据库不可达绝不等同于未发布。"""
        try:
            with self.sessions() as session:
                version = session.get(DocumentVersion, version_id)
                if version is None:
                    return "unknown"
                doc = session.get(Document, version.document_id)
                if doc.active_version_id == version_id and version.status == "ready":
                    return "published"
                if version.status in ("ready", "retired"):
                    return "unknown"
                return "unpublished"
        except SQLAlchemyError:
            return "unknown"

    @retry_transaction
    def fail(self, version_id, code):
        """先撤销发布资格再清理外部数据；返回 False 表示不能安全补偿。"""
        with self.sessions.begin() as session:
            version = session.get(DocumentVersion, version_id)
            if version is None:
                return False
            doc = session.get(Document, version.document_id, with_for_update=True)
            version = session.get(DocumentVersion, version_id, with_for_update=True, populate_existing=True)
            if doc.active_version_id == version_id or version.status in ("ready", "retired"):
                return False
            version.status = "failed"
            version.error_code = code
            latest_no = session.scalar(
                select(func.max(DocumentVersion.version_no)).where(DocumentVersion.document_id == doc.id)
            )
            if doc.status not in ("deleting", "deleted") and version.version_no == latest_no:
                doc.status = "ready" if doc.active_version_id else "failed"
            session.execute(
                update(IngestionRequest)
                .where(IngestionRequest.document_version_id == version_id)
                .values(result_status="failed")
            )
            return True

    @retry_transaction
    def cleanup_result(self, version_id, complete, file_removed):
        with self.sessions.begin() as session:
            version = session.get(DocumentVersion, version_id, with_for_update=True)
            if version and version.status == "failed":
                version.stage = "failed" if complete else "cleanup_pending"
                if file_removed:
                    version.file_path = None

    def clear_failed_chunks(self, version_id):
        with self.sessions.begin() as session:
            version = session.get(DocumentVersion, version_id, with_for_update=True)
            if version is None or version.status != "failed":
                return
            session.execute(delete(ChunkOccurrence).where(ChunkOccurrence.document_version_id == version_id))
            session.execute(delete(DocumentChunk).where(DocumentChunk.document_version_id == version_id))

    @staticmethod
    def _version_data(version):
        if version is None:
            return {}
        return {
            "document_version_id": str(version.id),
            "stage": version.stage,
            "error_code": version.error_code,
            "raw_chunk_count": version.raw_chunk_count,
            "unique_chunk_count": version.unique_chunk_count,
            "duplicate_chunk_count": version.duplicate_chunk_count,
            "chunk_count": version.unique_chunk_count,
        }

    def _doc_data(self, session, doc, version_id=None):
        version = (
            session.get(DocumentVersion, version_id or doc.active_version_id)
            if (version_id or doc.active_version_id)
            else session.scalar(
                select(DocumentVersion)
                .where(DocumentVersion.document_id == doc.id)
                .order_by(DocumentVersion.version_no.desc())
                .limit(1)
            )
        )
        return {
            "document_id": str(doc.id),
            "kb_id": str(doc.kb_id),
            "file_name": doc.file_name,
            "status": doc.status,
            "active_version_id": str(doc.active_version_id) if doc.active_version_id else None,
            **self._version_data(version),
        }

    def detail(self, kb_id, owner_id, doc_id, version_id=None):
        with self.sessions() as session:
            self._kb(session, kb_id, owner_id)
            doc = session.get(Document, doc_id)
            if doc is None or doc.kb_id != kb_id:
                raise DomainError("DOCUMENT_NOT_FOUND", "文档不存在", 404)
            return self._doc_data(session, doc, version_id)

    def list_documents(self, kb_id, owner_id, offset=0, limit=20, status=None, key=None):
        with self.sessions() as session:
            self._kb(session, kb_id, owner_id)
            query = select(Document).where(Document.kb_id == kb_id)
            if status:
                query = query.where(Document.status == status)
            req = None
            if key:
                req = session.scalar(
                    select(IngestionRequest).where(
                        IngestionRequest.kb_id == kb_id, IngestionRequest.idempotency_key == key
                    )
                )
                if req is None:
                    return {"items": [], "offset": offset, "limit": limit}
                query = query.where(Document.id == req.document_id)
            docs = session.scalars(query.order_by(Document.id.desc()).offset(offset).limit(limit)).all()
            return {
                "items": [self._doc_data(session, doc) for doc in docs],
                "offset": offset,
                "limit": limit,
                "request_status": req.result_status if req else None,
            }

    def active_versions(self, kb_id, owner_id, document_ids=None):
        with self.sessions() as session:
            self._kb(session, kb_id, owner_id)
            query = (
                select(DocumentVersion)
                .join(Document, Document.active_version_id == DocumentVersion.id)
                .where(Document.kb_id == kb_id, Document.status == "ready", DocumentVersion.status == "ready")
            )
            if document_ids is not None:
                if not document_ids:
                    return []
                found = set(
                    session.scalars(
                        select(Document.id).where(Document.kb_id == kb_id, Document.id.in_(document_ids))
                    )
                )
                if found != set(document_ids):
                    raise DomainError("DOCUMENT_NOT_FOUND", "文档范围包含不存在或不可访问的文档", 404)
                query = query.where(Document.id.in_(document_ids))
            return list(session.scalars(query))

    def resolve_chunks(self, kb_id, owner_id, keys):
        with self.sessions() as session:
            self._kb(session, kb_id, owner_id)
            if not keys:
                return []
            rows = session.execute(
                select(DocumentChunk, DocumentVersion, Document)
                .join(DocumentVersion, DocumentChunk.document_version_id == DocumentVersion.id)
                .join(Document, DocumentVersion.document_id == Document.id)
                .where(
                    DocumentChunk.chunk_key.in_(keys),
                    Document.kb_id == kb_id,
                    Document.status == "ready",
                    DocumentVersion.status == "ready",
                    Document.active_version_id == DocumentVersion.id,
                )
            ).all()
            mapped = {row[0].chunk_key: row for row in rows}
            if set(mapped) != set(keys):
                raise DomainError("CONTEXT_STALE", "片段不存在、不可访问或版本已失效，请重新检索", 409)
            output = []
            for key in dict.fromkeys(keys):
                chunk, version, doc = mapped[key]
                occurrences = session.scalars(
                    select(ChunkOccurrence)
                    .where(ChunkOccurrence.chunk_id == chunk.id)
                    .order_by(ChunkOccurrence.occurrence_index, ChunkOccurrence.location_index)
                ).all()
                locations = [
                    {
                        name: getattr(item, name)
                        for name in (
                            "heading",
                            "page_start",
                            "page_end",
                            "source_start",
                            "source_end",
                            "occurrence_index",
                            "location_index",
                        )
                    }
                    for item in occurrences
                ]
                output.append(
                    {
                        "chunk_key": key,
                        "document_id": str(doc.id),
                        "document_version_id": str(version.id),
                        "text": chunk.text,
                        "file_name": doc.file_name,
                        "locations": locations,
                        "heading": locations[0]["heading"] if locations else "",
                        "page_start": locations[0]["page_start"] if locations else 0,
                        "page_end": locations[0]["page_end"] if locations else 0,
                        "embedding_fingerprint": version.embedding_fingerprint,
                        "collection_name": version.collection_name,
                    }
                )
            return output

    def source(self, kb_id, owner_id, doc_id, version_id=None):
        with self.sessions() as session:
            self._kb(session, kb_id, owner_id)
            doc = session.get(Document, doc_id)
            if doc is None or doc.kb_id != kb_id or doc.status in ("deleting", "deleted"):
                raise DomainError("DOCUMENT_NOT_FOUND", "文档不可访问", 404)
            version = (
                session.get(DocumentVersion, version_id or doc.active_version_id)
                if (version_id or doc.active_version_id)
                else None
            )
            if (
                version is None
                or version.document_id != doc_id
                or not version.file_path
                or version.status not in ("ready", "retired")
            ):
                raise DomainError("SOURCE_NOT_FOUND", "原文件不可用", 404)
            return version.file_path, doc.file_name

    @retry_transaction
    def begin_delete(self, kb_id, owner_id, doc_id):
        with self.sessions.begin() as session:
            self._kb(session, kb_id, owner_id)
            doc = session.get(Document, doc_id, with_for_update=True)
            if doc is None or doc.kb_id != kb_id:
                raise DomainError("DOCUMENT_NOT_FOUND", "文档不存在", 404)
            if doc.status == "deleted":
                return []
            if doc.status == "processing":
                raise DomainError("DOCUMENT_PROCESSING", "文档仍在入库，处理完成或恢复后再删除", 409, True)
            doc.status = "deleting"
            doc.active_version_id = None
            versions = session.scalars(
                select(DocumentVersion).where(DocumentVersion.document_id == doc_id).with_for_update()
            ).all()
            for version in versions:
                version.status = "retired" if version.status == "ready" else "failed"
            return [(v.id, v.collection_name, v.file_path) for v in versions]

    @retry_transaction
    def finish_delete(self, kb_id, owner_id, doc_id):
        with self.sessions.begin() as session:
            self._kb(session, kb_id, owner_id)
            doc = session.get(Document, doc_id, with_for_update=True)
            if doc.status == "deleted":
                return
            if doc.status != "deleting":
                raise DomainError("DELETE_CONFLICT", "文档状态已变化", 409)
            ids = select(DocumentVersion.id).where(DocumentVersion.document_id == doc_id)
            session.execute(delete(ChunkOccurrence).where(ChunkOccurrence.document_version_id.in_(ids)))
            session.execute(delete(DocumentChunk).where(DocumentChunk.document_version_id.in_(ids)))
            session.execute(
                update(DocumentVersion).where(DocumentVersion.document_id == doc_id).values(file_path=None)
            )
            session.execute(
                update(IngestionRequest)
                .where(IngestionRequest.document_id == doc_id)
                .values(result_status="deleted")
            )
            doc.status = "deleted"
            doc.dedupe_key = None

    def stale_versions(self, seconds):
        with self.sessions() as session:
            cutoff = utcnow() - timedelta(seconds=seconds)
            return list(
                session.scalars(
                    select(DocumentVersion).where(
                        DocumentVersion.status == "processing", DocumentVersion.created_at < cutoff
                    )
                )
            )

    def recovery_versions(self, seconds):
        with self.sessions() as session:
            cutoff = utcnow() - timedelta(seconds=seconds)
            return list(
                session.scalars(
                    select(DocumentVersion).where(
                        or_(
                            and_(DocumentVersion.status == "processing", DocumentVersion.created_at < cutoff),
                            and_(
                                DocumentVersion.status == "failed", DocumentVersion.stage == "cleanup_pending"
                            ),
                        )
                    )
                )
            )
