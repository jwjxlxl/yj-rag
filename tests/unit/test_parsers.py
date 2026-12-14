import codecs
import zipfile

import pymupdf
import pytest
from docx import Document

from app.core.config import Settings
from app.core.exceptions import DomainError
from app.infrastructure.parsers.docx_parser import DOCXParser
from app.infrastructure.parsers.pdf_parser import PDFParser
from app.infrastructure.parsers.registry import ParserRegistry
from app.infrastructure.parsers.text_parser import decode_text


def parser():
    return ParserRegistry(Settings(_env_file=None))


@pytest.mark.parametrize(
    "raw", ["知识库\n\n文档内容".encode(), codecs.BOM_UTF16_LE + "知识库\n\n文档内容".encode("utf-16-le")]
)
def test_text_encoding_and_offsets(tmp_path, raw):
    path = tmp_path / "notes.txt"
    path.write_bytes(raw)
    result = parser().parse(path)
    assert [segment.text for segment in result.segments] == ["知识库", "文档内容"]
    assert result.segments[0].source_start == 0
    assert result.segments[1].source_start == len("知识库\n\n")


def test_binary_text_is_not_silently_decoded():
    with pytest.raises(DomainError) as error:
        decode_text(b"\x00\x01binary")
    assert error.value.code == "TEXT_DECODE_FAILED"


@pytest.mark.parametrize(
    "suffix,data,code",
    [
        (".txt", b"", "EMPTY_FILE"),
        (".md", b" \n\t ", "EMPTY_DOCUMENT"),
        (".pdf", b"not a pdf", "UNSUPPORTED_FILE_TYPE"),
        (".txt", b"%PDF-1.7 fake", "UNSUPPORTED_FILE_TYPE"),
        (".docx", b"not a zip", "UNSUPPORTED_FILE_TYPE"),
        (".exe", b"content", "UNSUPPORTED_FILE_TYPE"),
    ],
)
def test_invalid_files_have_domain_errors(tmp_path, suffix, data, code):
    path = tmp_path / ("file" + suffix)
    path.write_bytes(data)
    with pytest.raises(DomainError) as error:
        parser().parse(path)
    assert error.value.code == code


def test_markdown_preserves_sections_code_and_table(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text(
        "# Guide\n\nIntro\n\n```python\na = 1\n\nprint(a)\n```\n\n| Key | Value |\n| --- | --- |\n| A | B |\n",
        encoding="utf-8",
    )
    result = parser().parse(path)
    assert all(segment.heading == "Guide" for segment in result.segments)
    assert any("```python\na = 1\n\nprint(a)\n```" == segment.text for segment in result.segments)
    assert sum("| Key | Value |" in segment.text for segment in result.segments) == 1


def test_docx_keeps_paragraph_table_paragraph_order(tmp_path):
    document = Document()
    document.add_heading("Policy", level=1)
    document.add_paragraph("Before table")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Name", "Value"
    table.cell(1, 0).text, table.cell(1, 1).text = "Rule", "Yes"
    document.add_paragraph("After table")
    path = tmp_path / "policy.docx"
    document.save(path)
    result = parser().parse(path)
    assert [segment.text for segment in result.segments] == [
        "Policy",
        "Before table",
        "Name | Value\nRule | Yes",
        "After table",
    ]
    assert all(segment.heading == "Policy" for segment in result.segments)


def test_docx_rejects_generic_zip_and_expansion_limit(tmp_path):
    path = tmp_path / "invalid.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("readme.txt", "not a document")
    with pytest.raises(DomainError) as error:
        parser().parse(path)
    assert error.value.code == "UNSUPPORTED_FILE_TYPE"
    document = Document()
    document.add_paragraph("Hello")
    document.save(path)
    with pytest.raises(DomainError) as error:
        DOCXParser(max_uncompressed_bytes=1).parse(path)
    assert error.value.code == "FILE_TOO_LARGE"


def test_pdf_preserves_page_numbers_and_rejects_page_limit(tmp_path):
    path = tmp_path / "text.pdf"
    with pymupdf.open() as document:
        for text in ["First page", "Second page"]:
            page = document.new_page()
            page.insert_text((72, 72), text)
        document.save(path)
    result = parser().parse(path)
    assert [segment.page_start for segment in result.segments] == [1, 2]
    with pytest.raises(DomainError) as error:
        PDFParser(max_pages=1).parse(path)
    assert error.value.code == "FILE_TOO_LARGE"


def test_mixed_pdf_requires_ocr_instead_of_partial_ingestion(tmp_path):
    path = tmp_path / "mixed.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "Readable text")
        page = document.new_page()
        image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), False)
        image.clear_with(255)
        page.insert_image(page.rect, pixmap=image)
        document.save(path)
    with pytest.raises(DomainError) as error:
        parser().parse(path)
    assert error.value.code == "OCR_REQUIRED"
    recovered = PDFParser(ocr_page=lambda page: "Scanned result").parse(path)
    assert recovered.segments[-1].text == "Scanned result"
    assert recovered.segments[-1].page_start == 2


def test_encrypted_pdf_is_explicitly_rejected(tmp_path):
    path = tmp_path / "encrypted.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Secret document")
        document.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="reader")
    with pytest.raises(DomainError) as error:
        parser().parse(path)
    assert error.value.code == "DOCUMENT_PARSE_FAILED"


def test_damaged_pdf_with_pdf_signature_has_parse_error(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.7\nnot a valid PDF body")
    with pytest.raises(DomainError) as error:
        parser().parse(path)
    assert error.value.code == "DOCUMENT_PARSE_FAILED"
