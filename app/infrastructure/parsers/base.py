"""解析器公共契约和规范化文本坐标。"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from app.core.exceptions import DomainError
from app.models.domain import ParsedDocument, TextSegment


class DocumentParser(Protocol):
    def parse(self, path: Path) -> ParsedDocument:
        """解析文件；失败时抛出不含原文内容的领域异常。"""
        ...


def normalize_text(text: str) -> str:
    """仅规范化 Unicode、换行和控制字符，不改写事实或折叠代码缩进。"""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(c for c in text if c in "\n\t" or unicodedata.category(c) != "Cc")
    return text.strip()


def paragraphs(text: str) -> list[str]:
    return [value for part in re.split(r"\n\s*\n", text) if (value := normalize_text(part))]


def build_document(segments: list[TextSegment], warnings: list[str] | None = None) -> ParsedDocument:
    """为有序语义段生成统一文本坐标，段间用两个换行分隔。"""
    ordered: list[TextSegment] = []
    offset = 0
    for segment in segments:
        text = normalize_text(segment.text)
        if not text:
            continue
        ordered.append(replace(segment, text=text, source_start=offset, source_end=offset + len(text)))
        offset += len(text) + 2
    if not ordered:
        raise DomainError("EMPTY_DOCUMENT", "文档没有可解析的有效正文", status_code=422)
    return ParsedDocument(segments=ordered, warnings=warnings or [])
