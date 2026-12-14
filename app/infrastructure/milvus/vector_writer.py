"""只负责写入、可见性验证及按版本清理，不决定何时发布文档。"""

from collections.abc import Sequence

from app.core.exceptions import DomainError
from app.infrastructure.milvus._common import (
    call_timeout,
    embedding_dimensions,
    positive_id,
    unavailable,
    validate_vector,
)
from app.infrastructure.milvus.schema import INTEGER_FIELDS, STRING_LIMITS


class VectorWriter:
    def __init__(self, client, settings):
        self.client = client
        self.settings = settings
        self.collection = settings.milvus_collection
        self.dimensions = embedding_dimensions(settings)

    def _validated_records(self, version_id: int, records: Sequence[dict]) -> list[dict]:
        version_id = positive_id(version_id)
        limits = dict(STRING_LIMITS, text=self.settings.milvus_text_max_bytes)
        required = set(INTEGER_FIELDS) | set(limits) | {"dense_vector"}
        validated = []
        keys = set()
        document_scope = None
        for record in records:
            if not isinstance(record, dict) or set(record) != required:
                raise DomainError("INVALID_VECTOR_DATA", "向量记录字段不完整或包含禁止字段", 422)
            if record["document_version_id"] != version_id:
                raise DomainError("INVALID_VECTOR_DATA", "不能向同一写入批次混入其他版本", 422)
            for field in ("kb_id", "document_id", "document_version_id"):
                positive_id(record[field])
            current_scope = (record["kb_id"], record["document_id"])
            if document_scope is not None and current_scope != document_scope:
                raise DomainError("INVALID_VECTOR_DATA", "一个版本只能属于同一知识库和文档", 422)
            document_scope = current_scope
            for field in set(INTEGER_FIELDS) - {"kb_id", "document_id", "document_version_id"}:
                value = record[field]
                if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**63:
                    raise DomainError("INVALID_VECTOR_DATA", f"字段 {field} 必须为非负整数", 422)
            if record["page_end"] < record["page_start"] or record["source_end"] < record["source_start"]:
                raise DomainError("INVALID_VECTOR_DATA", "片段来源范围无效", 422)
            for field, maximum in limits.items():
                value = record[field]
                if not isinstance(value, str) or len(value.encode("utf-8")) > maximum:
                    raise DomainError("INVALID_VECTOR_DATA", f"字段 {field} 超过长度限制或类型不符", 422)
            if not record["chunk_key"] or not record["text"].strip():
                raise DomainError("INVALID_VECTOR_DATA", "片段标识和文本不能为空", 422)
            if record["chunk_key"] in keys:
                raise DomainError("INVALID_VECTOR_DATA", "写入前必须完成片段去重", 422)
            keys.add(record["chunk_key"])
            vector = validate_vector(record["dense_vector"], self.dimensions)
            validated.append(dict(record, dense_vector=vector))
        return validated

    def insert_chunks(
        self, version_id: int, records: Sequence[dict], *, deadline: float | None = None
    ) -> list[int]:
        """批量插入且只尝试一次；超时可能已经写入，由 Service 隔离整个版本。"""
        validated = self._validated_records(version_id, records)
        primary_keys: list[int] = []
        batch_size = self.settings.milvus_insert_batch_size
        try:
            for offset in range(0, len(validated), batch_size):
                batch = validated[offset : offset + batch_size]
                call_timeout(self.settings, deadline)
                # numeric timeout 会让 SDK 忽略 retry_times=0。单 RPC 超时由
                # client_factory 的公开 grpc.service_config 约束，不能删去。
                result = self.client.insert(
                    collection_name=self.collection,
                    data=batch,
                    timeout=None,
                    retry_times=0,
                    retry_on_rate_limit=False,
                )
                # 等待 RPC 超时不等于回滚；到期后不发布，由 Service 隔离清理。
                call_timeout(self.settings, deadline)
                ids = result.get("ids", [])
                if len(ids) != len(batch) or result.get("insert_count") != len(batch):
                    raise DomainError("MILVUS_WRITE_UNCERTAIN", "Milvus 写入结果无法确认", 503, True)
                if any(
                    isinstance(value, bool) or not isinstance(value, int) or not 0 < value < 2**63
                    for value in ids
                ):
                    raise DomainError("MILVUS_WRITE_UNCERTAIN", "Milvus 返回了无效的自动主键", 503, True)
                primary_keys.extend(ids)
            if len(set(primary_keys)) != len(primary_keys):
                raise DomainError("MILVUS_WRITE_UNCERTAIN", "Milvus 返回重复的自动主键", 503, True)
            return primary_keys
        except DomainError:
            raise
        except Exception as exc:
            raise DomainError(
                "MILVUS_WRITE_UNCERTAIN", "Milvus 写入结果无法确认，请核对版本状态", 503, True
            ) from exc

    def verify_version(self, version_id: int, expected_count: int, *, deadline: float | None = None) -> None:
        """以 Strong 读取核对唯一片段数量，而不是相信 insert 或本地计数。"""
        version_id = positive_id(version_id)
        if isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count < 0:
            raise DomainError("INVALID_VECTOR_DATA", "待验证的片段数量无效", 422)
        try:
            response = self.client.query(
                collection_name=self.collection,
                filter=f"document_version_id == {version_id}",
                output_fields=["count(*)"],
                consistency_level="Strong",
                timeout=call_timeout(self.settings, deadline),
            )
            if len(response) != 1 or response[0].get("count(*)") != expected_count:
                raise DomainError("MILVUS_VERSION_INCOMPLETE", "Milvus 中可见的片段数量与预期不符", 503, True)
        except DomainError:
            raise
        except Exception as exc:
            raise unavailable() from exc

    def delete_version(self, version_id: int, *, deadline: float | None = None) -> None:
        """按业务版本删除，即便插入响应中的 AutoID 丢失也可清理残留。"""
        version_id = positive_id(version_id)
        try:
            self.client.delete(
                collection_name=self.collection,
                filter=f"document_version_id == {version_id}",
                timeout=call_timeout(self.settings, deadline),
            )
            self.verify_version(version_id, 0, deadline=deadline)
        except DomainError:
            raise
        except Exception as exc:
            raise unavailable() from exc
