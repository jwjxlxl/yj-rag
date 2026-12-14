"""同步上传编排：外部调用不占用数据库长事务，发布后才报告成功。"""

import hashlib
import json
import logging
import time

from app.core.exceptions import DomainError
from app.services.deduplication_service import deduplicate

logger = logging.getLogger(__name__)


class UploadService:
    def __init__(self, settings, repository, storage, parsers, splitter, embedding, writer):
        self.settings = settings
        self.repo = repository
        self.storage = storage
        self.parsers = parsers
        self.splitter = splitter
        self.embedding = embedding
        self.writer = writer

    @property
    def pipeline(self):
        payload = {
            "splitter": self.splitter.fingerprint,
            "embedding": self.embedding.profile.fingerprint,
            "parser": "structured-v1",
            "milvus_schema": "dense-bm25-zh-v1",
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _check_deadline(deadline):
        if time.monotonic() >= deadline:
            raise DomainError("UPLOAD_TIMEOUT", "同步入库超过总时限", 504, True)

    def _cleanup(self, path):
        try:
            self.storage.cleanup(path)
        except Exception:
            logger.error("storage cleanup failed; requires reconciliation")

    def upload(self, owner_id, kb_id, upload, idempotency_key):
        start = time.monotonic()
        deadline = start + self.settings.upload_timeout_seconds
        stored = reservation = original = None
        stage = "validating"
        try:
            self.repo.require_kb(kb_id, owner_id)
            stored = self.storage.save_temporary(upload)
            self._check_deadline(deadline)
            reservation = self.repo.reserve(
                kb_id=kb_id,
                owner_id=owner_id,
                file_name=stored.original_name,
                file_hash=stored.sha256,
                pipeline=self.pipeline,
                profile=self.embedding.profile,
                collection_name=self.settings.milvus_collection,
                idempotency_key=idempotency_key,
            )
            if reservation.reused:
                result = self.repo.detail(kb_id, owner_id, reservation.document_id, reservation.version_id)
                return {**result, "reused": True, "elapsed_ms": round((time.monotonic() - start) * 1000)}
            version_id = reservation.version_id
            stage = "parsing"
            parsed = self.parsers.parse(stored.path, stored.suffix)
            self._check_deadline(deadline)
            stage = "chunking"
            self.repo.stage(version_id, stage)
            chunks = self.splitter.split(parsed)
            if not chunks:
                raise DomainError("EMPTY_DOCUMENT", "文档没有可入库的有效正文", 422)
            if len(chunks) > self.settings.max_chunks_per_upload:
                raise DomainError("FILE_TOO_LARGE", "文档切片数量超过同步上传上限", 413)
            unique = deduplicate(chunks, version_id, self.embedding.profile.document_prefix)
            self._check_deadline(deadline)
            stage = "embedding"
            self.repo.stage(version_id, stage)
            vectors = self.embedding.embed_documents(
                [item.chunk.embedding_text for item in unique], deadline=deadline
            )
            if len(vectors) != len(unique):
                raise DomainError("EMBEDDING_RESPONSE_INVALID", "向量与文本数量不匹配", 502)
            self._check_deadline(deadline)
            stage = "indexing"
            # 先保存可恢复的目标路径；移动与数据库之间没有原子事务。
            original = self.storage.destination(stored, reservation.document_id, version_id)
            self.repo.stage(version_id, stage, original)
            self.storage.promote(stored, reservation.document_id, version_id)
            records = []
            for item, vector in zip(unique, vectors, strict=True):
                location = item.occurrences[0][2]
                records.append(
                    {
                        "kb_id": kb_id,
                        "document_id": reservation.document_id,
                        "document_version_id": version_id,
                        "chunk_key": item.chunk_key,
                        "chunk_index": item.chunk.index,
                        "text": item.chunk.text,
                        "dense_vector": vector,
                        "file_name": stored.original_name,
                        "heading": location.heading,
                        "page_start": location.page_start,
                        "page_end": location.page_end,
                        "source_start": location.source_start,
                        "source_end": location.source_end,
                    }
                )
            ids = self.writer.insert_chunks(version_id, records, deadline=deadline)
            self.repo.save_chunks(version_id, unique, ids, len(chunks))
            self.writer.verify_version(version_id, len(unique), deadline=deadline)
            self._check_deadline(deadline)
            stage = "publishing"
            try:
                self.repo.publish(version_id)
            except Exception:
                # COMMIT 返回失败不等于回滚：只有核对已发布，才能恢复成功响应。
                state = self.repo.publication_state(version_id)
                if state != "published":
                    if state == "unknown":
                        raise DomainError(
                            "PUBLICATION_UNKNOWN", "发布结果暂时无法确认，请按幂等键查询", 503, True
                        ) from None
                    raise
            result = self.repo.detail(kb_id, owner_id, reservation.document_id, version_id)
            return {
                **result,
                "reused": False,
                "warnings": parsed.warnings,
                "elapsed_ms": round((time.monotonic() - start) * 1000),
            }
        except Exception as exc:
            if reservation and not reservation.reused:
                state = self.repo.publication_state(reservation.version_id)
                if state == "unpublished":
                    try:
                        if self.repo.fail(reservation.version_id, getattr(exc, "code", "INTERNAL_ERROR")):
                            vectors_removed = files_removed = False
                            try:
                                self.writer.delete_version(reservation.version_id)
                                self.repo.clear_failed_chunks(reservation.version_id)
                                vectors_removed = True
                            except Exception:
                                logger.error("vector cleanup pending version_id=%s", reservation.version_id)
                            try:
                                self.storage.cleanup(original)
                                files_removed = True
                            except Exception:
                                logger.error("file cleanup pending version_id=%s", reservation.version_id)
                            self.repo.cleanup_result(
                                reservation.version_id, vectors_removed and files_removed, files_removed
                            )
                    except Exception:
                        logger.error("upload compensation incomplete version_id=%s", reservation.version_id)
                if isinstance(exc, DomainError):
                    exc.details.update(document_id=str(reservation.document_id), stage=stage)
            raise
        finally:
            if stored:
                self._cleanup(stored.path)
            upload.file.close()
