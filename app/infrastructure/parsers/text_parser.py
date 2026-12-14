"""TXT 解码和段落提取。"""

from __future__ import annotations

import codecs
import unicodedata
from pathlib import Path

from charset_normalizer import from_bytes

from app.core.exceptions import DomainError
from app.infrastructure.parsers.base import build_document, paragraphs
from app.models.domain import ParsedDocument, TextSegment


def decode_text(raw: bytes) -> str:
    """优先确定性编码；无法可靠判断时明确拒绝，不使用 errors=ignore。"""
    if not raw:
        raise DomainError("EMPTY_FILE", "上传文件为空", status_code=422)
    try:
        if raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
            text = raw.decode("utf-32")
        elif raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            text = raw.decode("utf-16")
        else:
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                match = from_bytes(raw).best()
                if match is None or match.chaos > 0.2:
                    raise ValueError("Unknown encoding") from None
                text = str(match)
        # 文本后缀不能成为任意二进制内容的入口。
        if any(unicodedata.category(char) == "Cc" and char not in "\n\r\t" for char in text):
            raise ValueError("Binary control characters")
        return text
    except (UnicodeError, ValueError) as exc:
        raise DomainError(
            "TEXT_DECODE_FAILED", "无法可靠解码文本，请转换为 UTF-8 后上传", status_code=422
        ) from exc


class TextParser:
    def parse(self, path: Path) -> ParsedDocument:
        return build_document([TextSegment(text=text) for text in paragraphs(decode_text(path.read_bytes()))])
