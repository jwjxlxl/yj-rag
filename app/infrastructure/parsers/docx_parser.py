"""按 OOXML 中的真实顺序读取段落和表格。"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from lxml.etree import XMLSyntaxError

from app.core.exceptions import DomainError
from app.infrastructure.parsers.base import build_document
from app.models.domain import ParsedDocument, TextSegment


def validate_docx_archive(path: Path, max_uncompressed_bytes: int, max_members: int = 10000) -> None:
    """先检查 ZIP 目录，拒绝异常展开量和不含 Word 正文的压缩包。"""
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if len(members) > max_members or sum(item.file_size for item in members) > max_uncompressed_bytes:
                raise DomainError("FILE_TOO_LARGE", "DOCX 解压规模超过允许上限", status_code=413)
            names = {item.filename for item in members}
            if not {"[Content_Types].xml", "_rels/.rels", "word/document.xml"}.issubset(names):
                raise DomainError("UNSUPPORTED_FILE_TYPE", "文件不是有效的 Word DOCX 文档", status_code=415)
            if any(item.flag_bits & 1 for item in members):
                raise DomainError("DOCUMENT_PARSE_FAILED", "不支持加密的 DOCX 压缩包", status_code=422)
    except zipfile.BadZipFile as exc:
        raise DomainError("DOCUMENT_PARSE_FAILED", "DOCX 压缩结构已损坏", status_code=422) from exc


class DOCXParser:
    def __init__(self, max_uncompressed_bytes: int = 100 * 1024 * 1024, max_members: int = 10000) -> None:
        self.max_uncompressed_bytes = max_uncompressed_bytes
        self.max_members = max_members

    def parse(self, path: Path) -> ParsedDocument:
        validate_docx_archive(path, self.max_uncompressed_bytes, self.max_members)
        try:
            document = Document(path)
            segments: list[TextSegment] = []
            headings: list[tuple[int, str]] = []
            for element in document.element.body.iterchildren():
                if element.tag == qn("w:p"):
                    paragraph = Paragraph(element, document)
                    text = paragraph.text.strip()
                    style = paragraph.style.name if paragraph.style is not None else ""
                    match = re.match(r"(?:Heading|标题)\s*(\d+)", style, re.IGNORECASE)
                    if match and text:
                        level = int(match.group(1))
                        headings = [(depth, value) for depth, value in headings if depth < level]
                        headings.append((level, text))
                    if text:
                        segments.append(TextSegment(text=text, heading=" / ".join(v for _, v in headings)))
                elif element.tag == qn("w:tbl"):
                    table = Table(element, document)
                    rows = [
                        " | ".join(cell.text.replace("\n", " ").strip() for cell in row.cells)
                        for row in table.rows
                    ]
                    if rows:
                        segments.append(
                            TextSegment(text="\n".join(rows), heading=" / ".join(v for _, v in headings))
                        )
            return build_document(segments)
        except DomainError:
            raise
        except (ValueError, KeyError, OSError, XMLSyntaxError, zipfile.BadZipFile) as exc:
            raise DomainError(
                "DOCUMENT_PARSE_FAILED", "DOCX 文档结构已损坏或无法解析", status_code=422
            ) from exc
