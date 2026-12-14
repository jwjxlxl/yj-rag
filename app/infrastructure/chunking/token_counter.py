"""字符和 tokenizer 计量分别实现，不将字符数伪装成 token 数。"""

from __future__ import annotations

import hashlib
from pathlib import Path

from app.core.exceptions import DomainError


class CharacterCounter:
    fingerprint = "characters-v1"

    def count(self, text: str) -> int:
        return len(text)


class TokenCounter:
    def __init__(self, path: Path) -> None:
        try:
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_file(str(path))
            # tokenizer.json 可能携带训练/推理时的截断和 padding 配置，长度检查必须禁用。
            self.tokenizer.no_truncation()
            self.tokenizer.no_padding()
            self.fingerprint = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except Exception as exc:
            raise DomainError(
                "CONFIGURATION_ERROR", "TOKENIZER_PATH 不是可用的 tokenizer 文件", status_code=503
            ) from exc

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def boundaries(self, text: str) -> list[int]:
        """返回原字符串中的 token 边界，避免以字符索引假装 token 重叠。"""
        encoding = self.tokenizer.encode(text, add_special_tokens=False)
        return sorted({0, len(text), *(point for span in encoding.offsets for point in span)})


def make_counter(settings):
    if settings.chunk_length_unit == "characters":
        return CharacterCounter()
    if not settings.tokenizer_path or not Path(settings.tokenizer_path).is_file():
        raise DomainError("CONFIGURATION_ERROR", "Token 计量模式需要可用的 TOKENIZER_PATH", status_code=503)
    return TokenCounter(Path(settings.tokenizer_path))
