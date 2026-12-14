"""可选的本地 Embedding；未启用时不导入 PyTorch 或下载模型。"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence

from app.core.config import Settings
from app.core.exceptions import DomainError
from app.infrastructure.embeddings.base import validate_texts, validate_vectors
from app.models.domain import EmbeddingProfile


class SentenceTransformerEmbedding:
    """启动时只加载一次模型，编码前检查长度以避免库默认静默截断。"""

    def __init__(self, settings: Settings) -> None:
        self.profile = EmbeddingProfile(
            provider="sentence_transformers",
            model=settings.local_embedding_model,
            dimensions=settings.local_embedding_dimensions,
            revision=settings.embedding_revision,
            document_prefix=settings.local_embedding_document_prefix,
            query_prefix=settings.local_embedding_query_prefix,
            normalize=settings.local_embedding_normalize,
        )
        if not self.profile.model:
            raise DomainError("CONFIGURATION_ERROR", "缺少 LOCAL_EMBEDDING_MODEL", 503)
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise DomainError("CONFIGURATION_ERROR", "本地向量化依赖未安装，请安装可选依赖", 503) from None
        try:
            self.model = SentenceTransformer(
                settings.local_embedding_model, device=settings.local_embedding_device
            )
            actual_dimension = self.model.get_sentence_embedding_dimension()
        except Exception:
            raise DomainError(
                "CONFIGURATION_ERROR", "本地向量模型加载失败，请检查模型目录与设备", 503
            ) from None
        if actual_dimension != self.profile.dimensions:
            raise DomainError("CONFIGURATION_ERROR", "本地模型维度与 LOCAL_EMBEDDING_DIMENSIONS 不一致", 503)
        self.batch_size = settings.qwen_embedding_batch_size
        self._lock = threading.Lock()

    @staticmethod
    def _check_deadline(deadline: float | None) -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise DomainError("UPSTREAM_TIMEOUT", "本地向量化已超过处理时限", 504)

    def close(self) -> None:
        with self._lock:
            self.model = None

    def embed_query(self, text: str, *, deadline: float | None = None) -> list[float]:
        return self._encode([text], self.profile.query_prefix, deadline)[0]

    def embed_documents(self, texts: Sequence[str], *, deadline: float | None = None) -> list[list[float]]:
        return self._encode(texts, self.profile.document_prefix, deadline)

    def _encode(self, texts: Sequence[str], prefix: str, deadline: float | None) -> list[list[float]]:
        inputs = [prefix + text for text in validate_texts(texts)]
        if not inputs:
            return []
        self._check_deadline(deadline)
        # 模型共享，但推理串行化；阻塞锁也遵守外层总时限。
        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        acquired = self._lock.acquire() if remaining is None else self._lock.acquire(timeout=remaining)
        if not acquired:
            raise DomainError("UPSTREAM_TIMEOUT", "等待本地向量模型超时", 504)
        try:
            self._check_deadline(deadline)
            if self.model is None:
                raise DomainError("EMBEDDING_CALL_FAILED", "本地向量模型已关闭", 503)
            tokenizer = getattr(self.model, "tokenizer", None)
            max_length = getattr(self.model, "max_seq_length", None)
            if tokenizer is None or not isinstance(max_length, int) or max_length <= 0:
                raise DomainError("CONFIGURATION_ERROR", "本地模型未提供可验证的 tokenizer 和长度上限", 503)
            result: list[list[float]] = []
            for offset in range(0, len(inputs), self.batch_size):
                self._check_deadline(deadline)
                batch = inputs[offset : offset + self.batch_size]
                tokenized = tokenizer(batch, truncation=False, add_special_tokens=True)
                lengths = [len(ids) for ids in tokenized["input_ids"]]
                if len(lengths) != len(batch) or any(length > max_length for length in lengths):
                    raise DomainError("EMBEDDING_INPUT_TOO_LONG", "文本超过本地模型长度上限，请缩小切片", 422)
                encoded = self.model.encode(
                    batch,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=self.profile.normalize,
                )
                vectors = encoded.tolist() if hasattr(encoded, "tolist") else encoded
                self._check_deadline(deadline)
                result.extend(
                    validate_vectors(vectors, expected_count=len(batch), dimensions=self.profile.dimensions)
                )
            return result
        except DomainError:
            raise
        except Exception:
            raise DomainError("EMBEDDING_CALL_FAILED", "本地向量化执行失败", 502) from None
        finally:
            self._lock.release()
