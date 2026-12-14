"""根据显式配置创建 Provider，不做跨模型的自动故障切换。"""

import httpx

from app.core.config import Settings
from app.core.exceptions import DomainError
from app.infrastructure.embeddings.base import EmbeddingProvider
from app.infrastructure.embeddings.qwen_online import QwenOnlineEmbedding


def create_embedding_provider(settings: Settings, client: httpx.Client | None = None) -> EmbeddingProvider:
    if settings.embedding_provider == "qwen_online":
        return QwenOnlineEmbedding(settings, client=client)
    if settings.embedding_provider == "sentence_transformers":
        from app.infrastructure.embeddings.sentence_transformer_local import (
            SentenceTransformerEmbedding,
        )

        return SentenceTransformerEmbedding(settings)
    raise DomainError("CONFIGURATION_ERROR", "不支持的 EMBEDDING_PROVIDER", 503)
