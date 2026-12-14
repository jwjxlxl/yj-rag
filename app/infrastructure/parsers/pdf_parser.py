"""文本型 PDF 解析；扫描页显式要求 OCR，不悄悄遗漏页面。"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pymupdf

from app.core.exceptions import DomainError
from app.infrastructure.parsers.base import build_document, paragraphs
from app.models.domain import ParsedDocument, TextSegment


class PDFParser:
    def __init__(self, max_pages: int = 100, ocr_page: Callable | None = None) -> None:
        self.max_pages = max_pages
        self.ocr_page = ocr_page

    def parse(self, path: Path) -> ParsedDocument:
        try:
            with pymupdf.open(path) as document:
                if document.needs_pass:
                    raise DomainError("DOCUMENT_PARSE_FAILED", "PDF 已加密，请解密后上传", status_code=422)
                if document.page_count > self.max_pages:
                    raise DomainError("FILE_TOO_LARGE", "PDF 页数超过允许上限", status_code=413)
                segments: list[TextSegment] = []
                warnings: list[str] = []
                for index, page in enumerate(document, 1):
                    text = page.get_text("text", sort=True).strip()
                    images = page.get_image_info()
                    large_image = any(
                        pymupdf.Rect(info["bbox"]).get_area() >= page.rect.get_area() * 0.6 for info in images
                    )
                    needs_ocr = (not text and bool(images or page.get_drawings())) or (
                        large_image and len(text) < 100
                    )
                    if needs_ocr:
                        if self.ocr_page is None:
                            raise DomainError(
                                "OCR_REQUIRED",
                                f"PDF 第 {index} 页需要 OCR，当前未启用该能力",
                                status_code=422,
                            )
                        text = self.ocr_page(page).strip()
                        if not text:
                            raise DomainError(
                                "DOCUMENT_PARSE_FAILED",
                                f"PDF 第 {index} 页 OCR 未提取到文字",
                                status_code=422,
                            )
                    if not text:
                        warnings.append(f"第 {index} 页为空白页")
                    segments.extend(
                        TextSegment(text=value, page_start=index, page_end=index)
                        for value in paragraphs(text)
                    )
                return build_document(segments, warnings)
        except DomainError:
            raise
        except (RuntimeError, ValueError, OSError) as exc:
            raise DomainError("DOCUMENT_PARSE_FAILED", "PDF 已损坏或无法解析", status_code=422) from exc
