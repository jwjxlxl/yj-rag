"""精确输入去重，同时保留每次出现的来源。"""

from dataclasses import dataclass, field
import hashlib

from app.models.domain import SourceLocation, TextChunk


@dataclass
class UniqueChunk:
    chunk: TextChunk
    chunk_key: str
    occurrences: list[tuple[int, int, SourceLocation]] = field(default_factory=list)


def deduplicate(chunks: list[TextChunk], version_id: int, document_prefix: str = "") -> list[UniqueChunk]:
    by_content: dict[str, UniqueChunk] = {}
    for chunk in chunks:
        # 不信任调用者提供的 hash；计算实际送给 Provider 的文档输入。
        digest = hashlib.sha256((document_prefix + chunk.embedding_text).encode("utf-8")).hexdigest()
        chunk.content_hash = digest
        if digest not in by_content:
            key = hashlib.sha256(f"{version_id}:{digest}".encode()).hexdigest()
            by_content[digest] = UniqueChunk(chunk, key)
        item = by_content[digest]
        for location_index, location in enumerate(chunk.locations or [SourceLocation()]):
            item.occurrences.append((chunk.index, location_index, location))
    return list(by_content.values())
