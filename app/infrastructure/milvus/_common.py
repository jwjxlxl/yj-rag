"""SDK 调用的超时与输入校验公共逻辑。"""

import math
import time
from numbers import Real

from app.core.exceptions import DomainError


def call_timeout(settings, deadline: float | None = None, *, error_code: str = "UPLOAD_TIMEOUT") -> float:
    timeout = float(getattr(settings, "milvus_timeout_seconds", 20))
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise DomainError(error_code, "处理已超过总时限", status_code=504)
        timeout = min(timeout, remaining)
    return timeout


def positive_id(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value < 2**63:
        raise DomainError("INVALID_VECTOR_DATA", "文档和知识库标识必须为正整数", status_code=422)
    return value


def validate_vector(vector, dimensions: int) -> list[float]:
    if not isinstance(vector, (list, tuple)) or len(vector) != dimensions:
        raise DomainError("EMBEDDING_RESPONSE_INVALID", "向量维度不匹配", status_code=502)
    if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in vector):
        raise DomainError("EMBEDDING_RESPONSE_INVALID", "向量包含无效数值", status_code=502)
    return [float(value) for value in vector]


def unavailable() -> DomainError:
    return DomainError("MILVUS_UNAVAILABLE", "Milvus 服务调用失败", status_code=503, retryable=True)


def embedding_dimensions(settings) -> int:
    if settings.embedding_provider == "sentence_transformers":
        return settings.local_embedding_dimensions
    return settings.qwen_embedding_dimensions
