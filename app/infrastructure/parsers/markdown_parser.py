"""Markdown 结构提取，保留标题上下文与完整代码块/表格。"""

from __future__ import annotations

from pathlib import Path

from markdown_it import MarkdownIt

from app.infrastructure.parsers.base import build_document
from app.infrastructure.parsers.text_parser import decode_text
from app.models.domain import ParsedDocument, TextSegment


class MarkdownParser:
    def __init__(self) -> None:
        self.parser = MarkdownIt("commonmark").enable("table")

    def parse(self, path: Path) -> ParsedDocument:
        text = decode_text(path.read_bytes()).replace("\r\n", "\n").replace("\r", "\n")
        tokens = self.parser.parse(text)
        lines = text.splitlines()
        headings: list[tuple[int, str]] = []
        segments: list[TextSegment] = []
        index = 0
        while index < len(tokens):
            token = tokens[index]
            if token.type == "heading_open":
                level = int(token.tag[1:])
                title = tokens[index + 1].content
                headings = [(depth, value) for depth, value in headings if depth < level]
                headings.append((level, title))
            heading = " / ".join(value for _, value in headings)
            if token.type == "table_open":
                start, end = token.map or (0, 0)
                segments.append(TextSegment(text="\n".join(lines[start:end]), heading=heading))
                while index < len(tokens) and tokens[index].type != "table_close":
                    index += 1
            elif token.type in {"fence", "code_block"}:
                # 带围栏保留代码语言，同时阻止分块阶段把短代码中的空行当段落。
                code = f"```{token.info}\n{token.content.rstrip()}\n```"
                segments.append(TextSegment(text=code, heading=heading))
            elif token.type == "inline":
                # inline.content 保留链接、列表正文和强调文本，避免丢失用户文档字符。
                segments.append(TextSegment(text=token.content, heading=heading))
            index += 1
        return build_document(segments)
