"""按受支持后缀选择解析器，并校验真实文件签名。"""

from __future__ import annotations

from pathlib import Path

from app.core.exceptions import DomainError
from app.infrastructure.parsers.docx_parser import DOCXParser
from app.infrastructure.parsers.markdown_parser import MarkdownParser
from app.infrastructure.parsers.pdf_parser import PDFParser
from app.infrastructure.parsers.text_parser import TextParser
from app.models.domain import ParsedDocument


class ParserRegistry:
    def __init__(self, settings) -> None:
        self.parsers = {
            ".txt": TextParser(),
            ".md": MarkdownParser(),
            ".pdf": PDFParser(max_pages=settings.max_document_pages),
            ".docx": DOCXParser(
                max_uncompressed_bytes=settings.max_docx_uncompressed_mb * 1024 * 1024,
                max_members=settings.max_docx_members,
            ),
        }

    def parse(self, path: Path, suffix: str | None = None) -> ParsedDocument:
        path = Path(path)
        extension = (suffix or path.suffix).lower()
        if extension not in self.parsers:
            raise DomainError("UNSUPPORTED_FILE_TYPE", "仅支持 txt、md、pdf、docx 文件", status_code=415)
        if path.stat().st_size == 0:
            raise DomainError("EMPTY_FILE", "上传文件为空", status_code=422)
        with path.open("rb") as stream:
            signature = stream.read(8)
        if extension == ".pdf" and not signature.startswith(b"%PDF-"):
            raise DomainError("UNSUPPORTED_FILE_TYPE", "文件内容与 PDF 格式不匹配", status_code=415)
        if extension == ".docx" and not signature.startswith(b"PK"):
            raise DomainError("UNSUPPORTED_FILE_TYPE", "文件内容与 DOCX 格式不匹配", status_code=415)
        if extension in {".txt", ".md"} and signature.startswith(
            (b"%PDF-", b"PK\x03\x04", b"\x89PNG\r\n", b"\xff\xd8\xff")
        ):
            raise DomainError("UNSUPPORTED_FILE_TYPE", "文件内容与文本格式不匹配", status_code=415)
        return self.parsers[extension].parse(path)
