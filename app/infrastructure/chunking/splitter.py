"""按结构分组，再按实际计量方式切分，保留跨页来源和可控重叠。"""

from __future__ import annotations

import hashlib
import json
import re
from bisect import bisect_left, bisect_right

from app.core.exceptions import DomainError
from app.infrastructure.chunking.token_counter import make_counter
from app.models.domain import ParsedDocument, SourceLocation, TextChunk, TextSegment


class TextSplitter:
    def __init__(self, settings) -> None:
        self.counter = make_counter(settings)
        self.size = (
            settings.chunk_target_tokens
            if settings.chunk_length_unit == "tokens"
            else settings.chunk_size_chars
        )
        self.overlap = (
            settings.chunk_overlap_tokens
            if settings.chunk_length_unit == "tokens"
            else settings.chunk_overlap_chars
        )
        self.max_chunks = settings.max_chunks_per_upload
        self.max_bytes = settings.milvus_text_max_bytes
        self.prefix = (
            settings.local_embedding_document_prefix
            if settings.embedding_provider == "sentence_transformers"
            else ""
        )
        if self.size <= 0 or not 0 <= self.overlap < self.size:
            raise DomainError("INVALID_CHUNK_CONFIG", "切片大小须为正数，重叠须小于切片大小", status_code=422)
        if self.counter.count(self.prefix) >= self.size:
            raise DomainError("INVALID_CHUNK_CONFIG", "模型文档前缀已用尽切片预算", status_code=422)
        self.fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "version": "structural-v2",
                    "counter": self.counter.fingerprint,
                    "size": self.size,
                    "overlap": self.overlap,
                    "max_bytes": self.max_bytes,
                    "prefix": self.prefix,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()

    def _fits(self, text: str, extra_prefix: str = "") -> bool:
        return (
            len((extra_prefix + text).encode("utf-8")) <= self.max_bytes
            and self.counter.count(self.prefix + extra_prefix + text) <= self.size
        )

    def _fitting_end(self, text: str, prefix: str) -> int:
        # VARCHAR 字节上限提供字符长度的硬上界，避免反复 tokenize 整份长文档。
        limit = min(len(text), self.max_bytes - len(prefix.encode("utf-8")))
        candidate = text[:limit]
        if self._fits(candidate, prefix):
            return limit
        # 使用字符坐标切割 Unicode，再用真正 tokenizer 检查每个候选。
        low, high = 0, limit
        while low < high:
            middle = (low + high + 1) // 2
            if self._fits(text[:middle], prefix):
                low = middle
            else:
                high = middle - 1
        if low == 0:
            raise DomainError("INVALID_CHUNK_CONFIG", "切片预算不足以容纳单个字符及模型前缀", status_code=422)
        if hasattr(self.counter, "boundaries"):
            boundary = max(
                (offset for offset in self.counter.boundaries(candidate) if 0 < offset <= low), default=low
            )
            if self._fits(text[:boundary], prefix):
                low = boundary
        return low

    def _suffix_start(self, text: str) -> int:
        if self.overlap == 0:
            return len(text)
        low, high = 0, len(text)
        while low < high:
            middle = (low + high) // 2
            if self.counter.count(text[middle:]) <= self.overlap:
                high = middle
            else:
                low = middle + 1
        if hasattr(self.counter, "boundaries"):
            # 向后取实际 token 边界，重叠量不会超过预算。
            low = next(
                (
                    offset
                    for offset in self.counter.boundaries(text)
                    if offset >= low and self.counter.count(text[offset:]) <= self.overlap
                ),
                len(text),
            )
        return low

    def _windows(
        self,
        text: str,
        prefix: str = "",
        line_boundaries: bool = False,
        separators: list[tuple[int, int]] | None = None,
    ):
        separators = separators or []
        separator_starts = [left for left, _ in separators]
        start = 0
        while start < len(text):
            separator_index = bisect_right(separator_starts, start) - 1
            if separator_index >= 0 and start < separators[separator_index][1]:
                # 只跳过分组时插入的段间分隔符；不删除代码缩进或正文中的空白。
                start = separators[separator_index][1]
                if start >= len(text):
                    return
            end = start + self._fitting_end(text[start:], prefix)
            if end < len(text):
                # 在预算的后半段选句末/行末，避免因为很早的分隔符造成大量碎片。
                pattern = r"\n" if line_boundaries else r"[。！？.!?\n]"
                boundaries = [match.end() for match in re.finditer(pattern, text[start:end])]
                preferred = next(
                    (
                        value
                        for value in reversed(boundaries)
                        if line_boundaries or value >= (end - start) // 2
                    ),
                    None,
                )
                if preferred and self._fits(text[start : start + preferred], prefix):
                    end = start + preferred
            separator_index = bisect_left(separator_starts, end) - 1
            if separator_index >= 0:
                left, right = separators[separator_index]
                if start < left < end <= right:
                    # 边界分隔符不属于正文，避免同一段因位于首尾而得到不同哈希。
                    end = left
            yield start, end
            if end == len(text):
                return
            next_start = start + self._suffix_start(text[start:end])
            if line_boundaries:
                # 表格重叠按完整行保留；不能为满足重叠预算从某行单元格中间起步。
                next_start = (
                    next(
                        (
                            match.end()
                            for match in re.finditer(r"\n", text[start:end])
                            if start + match.end() >= next_start
                        ),
                        end - start,
                    )
                    + start
                )
            # 高重叠、Unicode 多 token 字符等边界下也必须推进，不能无限循环。
            start = min(end, max(start + 1, next_start))

    @staticmethod
    def _location(segment: TextSegment, start: int, end: int) -> SourceLocation:
        return SourceLocation(
            heading=segment.heading,
            page_start=segment.page_start,
            page_end=segment.page_end,
            source_start=segment.source_start + start,
            source_end=segment.source_start + end,
        )

    def _append(self, chunks: list[TextChunk], text: str, locations: list[SourceLocation]) -> None:
        if not text.strip():
            return
        if len(chunks) >= self.max_chunks:
            raise DomainError("FILE_TOO_LARGE", "文本切片数量超过单次上传上限", status_code=413)
        if not self._fits(text):
            raise DomainError("INVALID_CHUNK_CONFIG", "切片超出长度或字节预算", status_code=422)
        chunks.append(
            TextChunk(
                index=len(chunks),
                text=text,
                embedding_text=text,
                content_hash=hashlib.sha256((self.prefix + text).encode("utf-8")).hexdigest(),
                locations=locations,
                unit_count=self.counter.count(self.prefix + text),
            )
        )

    def _table_chunks(self, segment: TextSegment, chunks: list[TextChunk]) -> bool:
        lines = segment.text.splitlines(keepends=True)
        if len(lines) < 2 or not all("|" in value for value in lines):
            return False
        header_lines = 2 if len(lines) > 2 and re.fullmatch(r"[\s|:\-]+", lines[1]) else 1
        header = "".join(lines[:header_lines])
        if not header.endswith("\n"):
            header += "\n"
        if not self._fits(header + "字"):
            return False
        body_start = len("".join(lines[:header_lines]))
        body = segment.text[body_start:]
        for start, end in self._windows(body, header, line_boundaries=True):
            self._append(
                chunks,
                header + body[start:end],
                [
                    self._location(segment, 0, body_start),
                    self._location(segment, body_start + start, body_start + end),
                ],
            )
        return True

    def split(self, document: ParsedDocument) -> list[TextChunk]:
        """相同标题下的小段合并；过长段落切窗；长表每片重复表头。"""
        chunks: list[TextChunk] = []
        pending: list[TextSegment] = []

        def flush() -> None:
            if not pending:
                return
            text = "\n\n".join(segment.text for segment in pending)
            spans: list[tuple[int, int, TextSegment]] = []
            separators: list[tuple[int, int]] = []
            offset = 0
            for index, segment in enumerate(pending):
                spans.append((offset, offset + len(segment.text), segment))
                if index < len(pending) - 1:
                    separators.append((offset + len(segment.text), offset + len(segment.text) + 2))
                offset += len(segment.text) + 2
            for start, end in self._windows(text, separators=separators):
                locations = [
                    self._location(segment, max(start, left) - left, min(end, right) - left)
                    for left, right, segment in spans
                    if start < right and end > left
                ]
                self._append(chunks, text[start:end], locations)
            pending.clear()

        for segment in document.segments:
            if not segment.text.strip():
                continue
            atomic = segment.text.startswith("```") or (
                len(segment.text.splitlines()) >= 2 and all("|" in line for line in segment.text.splitlines())
            )
            if atomic:
                flush()
                if self._fits(segment.text):
                    self._append(chunks, segment.text, [self._location(segment, 0, len(segment.text))])
                elif not self._table_chunks(segment, chunks):
                    pending.append(segment)
                    flush()
                continue
            if pending and segment.heading != pending[-1].heading:
                flush()
            pending.append(segment)
        flush()
        if not chunks:
            raise DomainError("EMPTY_DOCUMENT", "文档没有可切分的有效正文", status_code=422)
        return chunks
