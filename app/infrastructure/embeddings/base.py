"""Embedding 的公共契约和输入输出校验。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

from app.core.exceptions import DomainError
from app.models.domain import EmbeddingProfile


class EmbeddingProvider(Protocol):
    """同一 Provider 同时编码文档与问题，禁止运行时隐式切换模型。"""

    profile: EmbeddingProfile

    def embed_documents(
        self, texts: Sequence[str], *, deadline: float | None = None
    ) -> list[list[float]]: ...

    def embed_query(self, text: str, *, deadline: float | None = None) -> list[float]: ...

    def close(self) -> None: ...


def validate_texts(texts: Sequence[str]) -> list[str]:
    """验证非空字符串，保留实际输入字符以保证内容指纹与模型输入一致。"""
    if isinstance(texts, (str, bytes)):
        raise DomainError("INVALID_EMBEDDING_INPUT", "向量化输入必须为文本列表", 422)
    result = list(texts)
    if any(not isinstance(text, str) or not text.strip() for text in result):
        raise DomainError("INVALID_EMBEDDING_INPUT", "向量化文本不能为空", 422)
    return result


def validate_vectors(vectors: object, *, expected_count: int, dimensions: int) -> list[list[float]]:
    """拒绝条数、维度、布尔值、非有限值及零向量，避免污染向量库。"""
    invalid = DomainError("EMBEDDING_RESPONSE_INVALID", "向量化服务返回了非法向量", 502)
    if not isinstance(vectors, list) or len(vectors) != expected_count:
        raise invalid
    result: list[list[float]] = []
    for row in vectors:
        if not isinstance(row, list) or len(row) != dimensions:
            raise invalid
        converted = []
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise invalid
            try:
                number = float(value)
            except (ValueError, OverflowError):
                raise invalid from None
            if not math.isfinite(number) or abs(number) > 3.4028234663852886e38:
                raise invalid
            converted.append(number)
        if not any(converted):
            raise invalid
        result.append(converted)
    return result
