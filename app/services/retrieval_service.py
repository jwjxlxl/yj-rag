"""检索负责授权版本选择，返回文本以 MySQL 原文为准。"""

import time

from app.core.exceptions import DomainError
from app.models.domain import SearchScope


class RetrievalService:
    def __init__(self, settings, repository, embedding, retriever, context_service):
        self.settings = settings
        self.repo = repository
        self.embedding = embedding
        self.retriever = retriever
        self.contexts = context_service

    def retrieve(self, owner_id, kb_id, question, top_n=8, document_ids=None, mode="hybrid", deadline=None):
        started = time.monotonic()
        deadline = deadline or started + self.settings.request_timeout_seconds
        if not question.strip() or len(question) > self.settings.max_question_chars:
            raise DomainError("INVALID_QUESTION", "问题为空或超过长度上限", 422)
        if not 1 <= top_n <= min(20, self.settings.fusion_top_k):
            raise DomainError("INVALID_TOP_N", "top_n 超过允许范围", 422)
        if mode not in ("hybrid", "dense"):
            raise DomainError("INVALID_SEARCH_MODE", "不支持的检索模式", 422)
        versions = self.repo.active_versions(kb_id, owner_id, document_ids)
        if len(versions) > self.settings.max_scope_versions:
            raise DomainError("SEARCH_SCOPE_TOO_LARGE", "文档范围过大，请指定文档范围", 422)
        for version in versions:
            if (
                version.embedding_fingerprint != self.embedding.profile.fingerprint
                or version.collection_name != self.settings.milvus_collection
            ):
                raise DomainError("COLLECTION_SCHEMA_MISMATCH", "已发布文档与当前模型配置不兼容", 503)
        if not versions:
            return {"items": [], "returned_count": 0, "search_mode": mode, "elapsed_ms": 0}
        vector = self.embedding.embed_query(question, deadline=deadline)
        scope = SearchScope(kb_id, [v.id for v in versions])
        if mode == "hybrid":
            hits = self.retriever.search_hybrid(
                question, vector, scope, self.settings.fusion_top_k, deadline=deadline
            )
        else:
            hits = self.retriever.search_dense(vector, scope, self.settings.fusion_top_k, deadline=deadline)
        by_key = {hit.chunk_key: hit for hit in hits}
        rows = self.contexts.resolve(owner_id, kb_id, list(by_key)[: self.settings.max_context_chunks])
        output = []
        seen_text = set()
        for row in rows:
            if row["text"] in seen_text:
                continue
            seen_text.add(row["text"])
            hit = by_key[row["chunk_key"]]
            output.append({**row, "rank": len(output) + 1, "score": hit.score, "score_type": hit.score_type})
            if len(output) >= top_n:
                break
        return {
            "items": output,
            "returned_count": len(output),
            "search_mode": mode,
            "elapsed_ms": round((time.monotonic() - started) * 1000),
        }
