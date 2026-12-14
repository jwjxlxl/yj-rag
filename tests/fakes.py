"""只用于隔离测试的外部服务替身；不模拟真实 Milvus 的排名质量。"""

from __future__ import annotations

import hashlib
from copy import deepcopy

from app.core.exceptions import DomainError
from app.infrastructure.llm.qwen_chat import INSUFFICIENT_ANSWER
from app.models.domain import ChatResult, EmbeddingProfile, SearchHit


class FakeEmbedding:
    def __init__(self, settings):
        self.profile = EmbeddingProfile(
            provider="qwen_online",
            model=settings.qwen_embedding_model,
            dimensions=settings.qwen_embedding_dimensions,
            revision=settings.embedding_revision,
        )
        self.document_calls = []
        self.query_calls = []
        self.closed = False

    def _vector(self, text):
        digest = hashlib.sha256(text.encode()).digest()
        return [(digest[index % len(digest)] + 1) / 256 for index in range(self.profile.dimensions)]

    def embed_documents(self, texts, *, deadline=None):
        self.document_calls.append(list(texts))
        return [self._vector(text) for text in texts]

    def embed_query(self, text, *, deadline=None):
        self.query_calls.append(text)
        return self._vector(text)

    def close(self):
        self.closed = True


class FakeChat:
    """calls 代表模拟网络调用；空上下文与真实 Provider 一样直接返回。"""

    def __init__(self):
        self.calls = []
        self.invocations = []
        self.closed = False

    def generate(self, question, contexts, *, deadline=None):
        call = {"question": question, "contexts": deepcopy(contexts)}
        self.invocations.append(call)
        if not contexts:
            return ChatResult(INSUFFICIENT_ANSWER, [], True)
        self.calls.append(call)
        first = contexts[0]
        return ChatResult(
            answer=f"{first['text']}[{first['citation_id']}]",
            citation_ids=[first["citation_id"]],
            insufficient_evidence=False,
            usage={"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        )

    def close(self):
        self.closed = True


class FakeWriter:
    """AutoID 使用超出 JS 安全整数范围的 ID，以验证 HTTP 层不泄漏精度。"""

    def __init__(self):
        self.records = {}
        self.insert_calls = []
        self.verify_calls = []
        self.deleted_versions = []
        self.next_id = 9_007_199_254_740_993

    def insert_chunks(self, version_id, records, *, deadline=None):
        self.insert_calls.append((version_id, deepcopy(records)))
        ids = []
        for record in records:
            assert "id" not in record
            assert "sparse_vector" not in record
            identifier = self.next_id
            self.next_id += 1
            self.records[identifier] = deepcopy(record)
            ids.append(identifier)
        return ids

    def verify_version(self, version_id, expected_count, *, deadline=None):
        self.verify_calls.append((version_id, expected_count))
        count = sum(row["document_version_id"] == version_id for row in self.records.values())
        if count != expected_count:
            raise DomainError("MILVUS_WRITE_INVALID", "模拟向量数量不匹配", 502)

    def delete_version(self, version_id, *, deadline=None):
        self.deleted_versions.append(version_id)
        self.records = {
            identifier: row
            for identifier, row in self.records.items()
            if row["document_version_id"] != version_id
        }


class FakeRetriever:
    def __init__(self, writer):
        self.writer = writer
        self.calls = []
        self.return_empty = False

    def search_hybrid(self, question, vector, scope, limit, *, deadline=None):
        return self._search(scope, limit, "hybrid")

    def search_dense(self, vector, scope, limit, *, deadline=None):
        return self._search(scope, limit, "dense")

    def _search(self, scope, limit, mode):
        self.calls.append({"scope": scope, "limit": limit, "mode": mode})
        if self.return_empty:
            return []
        allowed = set(scope.version_ids)
        rows = [
            row
            for _, row in sorted(self.writer.records.items())
            if row["kb_id"] == scope.kb_id and row["document_version_id"] in allowed
        ]
        return [
            SearchHit(
                chunk_key=row["chunk_key"],
                document_id=row["document_id"],
                document_version_id=row["document_version_id"],
                text=row["text"],
                file_name=row["file_name"],
                heading=row["heading"],
                page_start=row["page_start"],
                page_end=row["page_end"],
                score=1 / (60 + index + 1) if mode == "hybrid" else 1 / (index + 1),
                score_type="rrf" if mode == "hybrid" else "cosine",
            )
            for index, row in enumerate(rows[:limit])
        ]
