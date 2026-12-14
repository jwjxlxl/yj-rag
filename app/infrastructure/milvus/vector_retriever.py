"""dense 与原生 BM25 召回；过滤在 Milvus 内执行，RRF 只融合名次。"""

import math

from pymilvus import AnnSearchRequest, RRFRanker

from app.core.exceptions import DomainError
from app.infrastructure.milvus._common import (
    call_timeout,
    embedding_dimensions,
    positive_id,
    unavailable,
    validate_vector,
)
from app.infrastructure.milvus.schema import OUTPUT_FIELDS
from app.models.domain import SearchHit, SearchScope


def build_scope_filter(scope: SearchScope) -> str:
    """仅将经过类型检查的 ID 编入表达式，不接受用户提供的原始 filter。"""
    kb_id = positive_id(scope.kb_id)
    versions = sorted({positive_id(value) for value in scope.version_ids})
    if not versions:
        raise DomainError("INVALID_SEARCH_SCOPE", "检索范围中没有已发布版本", 422)
    return f"kb_id == {kb_id} and document_version_id in [{','.join(map(str, versions))}]"


class VectorRetriever:
    def __init__(self, client, settings):
        self.client = client
        self.settings = settings
        self.collection = settings.milvus_collection
        self.dimensions = embedding_dimensions(settings)

    def _validate(self, scope: SearchScope, limit: int) -> str:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= self.settings.fusion_top_k
        ):
            raise DomainError("INVALID_SEARCH_LIMIT", "检索数量超过候选上限", 422)
        if len(scope.version_ids) > self.settings.max_scope_versions:
            raise DomainError("SEARCH_SCOPE_TOO_LARGE", "检索版本数量超过服务器配置上限", 422)
        return build_scope_filter(scope)

    @staticmethod
    def _hits(result, score_type: str, scope: SearchScope) -> list[SearchHit]:
        if not isinstance(result, list) or len(result) != 1:
            raise DomainError("MILVUS_RESPONSE_INVALID", "Milvus 检索返回格式无效", 503)
        hits = []
        for row in result[0]:
            entity = row["entity"]
            version_id = int(entity["document_version_id"])
            # 服务端过滤是主防线；返回结果仍校验版本，发现异常不能混入上下文。
            if version_id not in scope.version_ids:
                raise DomainError("MILVUS_RESPONSE_INVALID", "Milvus 返回超出允许范围的片段", 503)
            score = float(row["distance"])
            if not math.isfinite(score):
                raise DomainError("MILVUS_RESPONSE_INVALID", "Milvus 返回无效分数", 503)
            hits.append(
                SearchHit(
                    chunk_key=entity["chunk_key"],
                    document_id=int(entity["document_id"]),
                    document_version_id=version_id,
                    text=entity["text"],
                    file_name=entity.get("file_name", ""),
                    heading=entity.get("heading", ""),
                    page_start=int(entity.get("page_start", 0)),
                    page_end=int(entity.get("page_end", 0)),
                    score=score,
                    score_type=score_type,
                )
            )
        return hits

    def search_dense(
        self, query_vector, scope: SearchScope, limit: int, *, deadline: float | None = None
    ) -> list[SearchHit]:
        if not scope.version_ids:
            return []
        expression = self._validate(scope, limit)
        vector = validate_vector(query_vector, self.dimensions)
        try:
            result = self.client.search(
                collection_name=self.collection,
                data=[vector],
                anns_field="dense_vector",
                filter=expression,
                limit=limit,
                search_params={"metric_type": "COSINE", "params": {"ef": max(limit, self.settings.hnsw_ef)}},
                output_fields=OUTPUT_FIELDS,
                consistency_level="Strong",
                timeout=call_timeout(self.settings, deadline, error_code="UPSTREAM_TIMEOUT"),
            )
            return self._hits(result, "cosine", scope)
        except DomainError:
            raise
        except Exception as exc:
            raise unavailable() from exc

    def search_hybrid(
        self, question: str, query_vector, scope: SearchScope, limit: int, *, deadline: float | None = None
    ) -> list[SearchHit]:
        if not scope.version_ids:
            return []
        expression = self._validate(scope, limit)
        vector = validate_vector(query_vector, self.dimensions)
        if not isinstance(question, str) or not question.strip():
            raise DomainError("INVALID_QUESTION", "问题不能为空", 422)
        dense_limit = max(limit, self.settings.dense_top_k)
        sparse_limit = max(limit, self.settings.bm25_top_k)
        requests = [
            AnnSearchRequest(
                data=[vector],
                anns_field="dense_vector",
                param={"metric_type": "COSINE", "params": {"ef": max(dense_limit, self.settings.hnsw_ef)}},
                limit=dense_limit,
                expr=expression,
            ),
            AnnSearchRequest(
                data=[question],
                anns_field="sparse_vector",
                param={"metric_type": "BM25", "params": {}},
                limit=sparse_limit,
                expr=expression,
            ),
        ]
        try:
            result = self.client.hybrid_search(
                collection_name=self.collection,
                reqs=requests,
                ranker=RRFRanker(k=self.settings.rrf_k),
                limit=limit,
                output_fields=OUTPUT_FIELDS,
                consistency_level="Strong",
                timeout=call_timeout(self.settings, deadline, error_code="UPSTREAM_TIMEOUT"),
            )
            return self._hits(result, "rrf", scope)
        except DomainError:
            raise
        except Exception as exc:
            raise unavailable() from exc
