"""千问兼容接口的在线 Embedding 实现。"""

from __future__ import annotations

from collections.abc import Sequence

import httpx

from app.core.config import Settings
from app.core.exceptions import DomainError
from app.infrastructure.embeddings.base import validate_texts, validate_vectors
from app.infrastructure.llm.http_transport import JsonHttpTransport
from app.models.domain import EmbeddingProfile


class QwenOnlineEmbedding:
    """分批向量化；输出顺序严格对应输入，任何失败均不切换 Provider。"""

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.profile = EmbeddingProfile(
            provider="qwen_online",
            model=settings.qwen_embedding_model,
            dimensions=settings.qwen_embedding_dimensions,
            revision=settings.embedding_revision,
        )
        self.batch_size = settings.qwen_embedding_batch_size
        self.transport = JsonHttpTransport(
            url=settings.qwen_embedding_url,
            api_key=settings.qwen_embedding_api_key.get_secret_value(),
            timeout=settings.qwen_embedding_timeout_seconds,
            error_code="EMBEDDING_CALL_FAILED",
            error_message="文本向量化服务调用失败",
            response_error_code="EMBEDDING_RESPONSE_INVALID",
            retries=settings.model_max_retries,
            backoff_seconds=settings.model_retry_backoff_seconds,
            client=client,
        )

    def close(self) -> None:
        self.transport.close()

    def embed_query(self, text: str, *, deadline: float | None = None) -> list[float]:
        return self.embed_documents([text], deadline=deadline)[0]

    def embed_documents(self, texts: Sequence[str], *, deadline: float | None = None) -> list[list[float]]:
        inputs = validate_texts(texts)
        vectors: list[list[float]] = []
        for offset in range(0, len(inputs), self.batch_size):
            batch = inputs[offset : offset + self.batch_size]
            body = self.transport.post_json(
                {
                    "model": self.profile.model,
                    "input": batch,
                    "dimensions": self.profile.dimensions,
                    "encoding_format": "float",
                },
                deadline=deadline,
            )
            vectors.extend(self._decode(body, len(batch)))
        return vectors

    def _decode(self, body: dict, expected_count: int) -> list[list[float]]:
        invalid = DomainError("EMBEDDING_RESPONSE_INVALID", "向量化服务返回数量或索引不匹配", 502)
        rows = body.get("data")
        if not isinstance(rows, list) or len(rows) != expected_count:
            raise invalid
        ordered: list[object] = [None] * expected_count
        seen: set[int] = set()
        for row in rows:
            if not isinstance(row, dict):
                raise invalid
            index = row.get("index")
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                or index >= expected_count
                or index in seen
            ):
                raise invalid
            seen.add(index)
            ordered[index] = row.get("embedding")
        return validate_vectors(ordered, expected_count=expected_count, dimensions=self.profile.dimensions)
