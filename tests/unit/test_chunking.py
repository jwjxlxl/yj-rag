import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from app.core.config import Settings
from app.core.exceptions import DomainError
from app.infrastructure.chunking.splitter import TextSplitter
from app.infrastructure.chunking.token_counter import TokenCounter
from app.infrastructure.parsers.base import build_document
from app.models.domain import ParsedDocument, TextSegment


def splitter(**changes):
    values = dict(chunk_length_unit="characters", chunk_size_chars=10, chunk_overlap_chars=3)
    values.update(changes)
    return TextSplitter(Settings(_env_file=None, **values))


def test_long_unbroken_text_has_exact_character_overlap_and_offsets():
    result = splitter().split(build_document([TextSegment(text="abcdefghijklmnopqrstuvwxyz")]))
    assert [chunk.text for chunk in result] == ["abcdefghij", "hijklmnopq", "opqrstuvwx", "vwxyz"]
    assert [chunk.locations[0].source_start for chunk in result] == [0, 7, 14, 21]
    assert all(chunk.unit_count <= 10 for chunk in result)


def test_unicode_byte_limit_is_independent_of_character_limit():
    result = splitter(milvus_text_max_bytes=12, chunk_overlap_chars=1).split(
        build_document([TextSegment(text="甲乙丙丁戊己庚辛")])
    )
    assert all(len(chunk.text.encode()) <= 12 for chunk in result)
    assert all(chunk.text for chunk in result)
    assert result[-1].locations[0].source_end == 8


def test_empty_document_and_chunk_limit():
    with pytest.raises(DomainError) as error:
        splitter().split(ParsedDocument(segments=[]))
    assert error.value.code == "EMPTY_DOCUMENT"
    with pytest.raises(DomainError) as error:
        splitter(max_chunks_per_upload=1).split(build_document([TextSegment(text="x" * 30)]))
    assert error.value.code == "FILE_TOO_LARGE"


def test_grouped_segments_keep_locations_and_overlap():
    document = build_document(
        [
            TextSegment(text="aaaaaa", heading="same", page_start=1, page_end=1),
            TextSegment(text="bbbbbb", heading="same", page_start=2, page_end=2),
        ]
    )
    result = splitter(chunk_size_chars=12, chunk_overlap_chars=2).split(document)
    assert len(result) >= 2
    assert result[0].text == "aaaaaa"
    assert result[1].text == "aa\n\nbbbbbb"
    assert any(location.page_start == 2 for chunk in result for location in chunk.locations)
    assert result[-1].locations[-1].source_end == document.segments[-1].source_end


@pytest.mark.parametrize("size", [8, 9, 10])
def test_structural_separators_do_not_split_identical_boundary_paragraphs(size):
    text = "报销需提交发票。"
    document = build_document([TextSegment(text=text), TextSegment(text=text)])
    result = splitter(chunk_size_chars=size, chunk_overlap_chars=0).split(document)
    assert [chunk.text for chunk in result] == [text, text]
    assert result[0].content_hash == result[1].content_hash
    assert [(chunk.locations[0].source_start, chunk.locations[0].source_end) for chunk in result] == [
        (0, 8),
        (10, 18),
    ]


def test_structural_separator_skipping_does_not_drop_code_indentation():
    document = build_document([TextSegment(text="```\n    print(1)\n    print(2)\n```")])
    result = splitter(chunk_size_chars=10, chunk_overlap_chars=0).split(document)
    assert "".join(chunk.text for chunk in result) == document.segments[0].text


def test_heading_boundary_and_short_code_are_not_split():
    document = build_document(
        [
            TextSegment(text="intro", heading="A"),
            TextSegment(text="```\nx\n```", heading="A"),
            TextSegment(text="other", heading="B"),
        ]
    )
    result = splitter(chunk_size_chars=20).split(document)
    assert [chunk.text for chunk in result] == ["intro", "```\nx\n```", "other"]


def test_long_table_repeats_header_and_preserves_header_location():
    text = "H | V\n" + "\n".join(f"r{i} | value{i}" for i in range(8))
    result = splitter(chunk_size_chars=35, chunk_overlap_chars=0).split(
        build_document([TextSegment(text=text)])
    )
    assert len(result) > 1
    assert all(chunk.text.startswith("H | V\n") for chunk in result)
    assert all(chunk.locations[0].source_start == 0 for chunk in result)
    assert all(chunk.unit_count <= 35 for chunk in result)


def test_table_overlap_preserves_whole_short_rows():
    rows = [f"r{i} | value{i}" for i in range(8)]
    text = "H | V\n" + "\n".join(rows)
    result = splitter(chunk_size_chars=40, chunk_overlap_chars=13).split(
        build_document([TextSegment(text=text)])
    )
    assert all(line in rows for chunk in result for line in chunk.text.splitlines()[1:])
    assert set(rows) == {line for chunk in result for line in chunk.text.splitlines()[1:]}


def test_token_mode_counts_tokens_disables_embedded_truncation(tmp_path):
    tokenizer = Tokenizer(
        WordLevel(
            {"[UNK]": 0, "alpha": 1, "beta": 2, "gamma": 3, "delta": 4, "epsilon": 5}, unk_token="[UNK]"
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.enable_truncation(max_length=1)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    counter = TokenCounter(path)
    assert counter.count("alpha beta gamma") == 3
    result = splitter(
        chunk_length_unit="tokens", tokenizer_path=path, chunk_target_tokens=3, chunk_overlap_tokens=1
    ).split(build_document([TextSegment(text="alpha beta gamma delta epsilon")]))
    assert len(result) > 1
    assert all(counter.count(chunk.text) <= 3 for chunk in result)
    assert all(chunk.unit_count == counter.count(chunk.text) for chunk in result)
    assert result[-1].locations[0].source_end == len("alpha beta gamma delta epsilon")


def test_token_mode_does_not_silently_fallback():
    with pytest.raises(DomainError) as error:
        splitter(chunk_length_unit="tokens", tokenizer_path=None)
    assert error.value.code == "CONFIGURATION_ERROR"


def test_local_document_prefix_is_included_in_budget_and_hash():
    result = splitter(
        embedding_provider="sentence_transformers", local_embedding_document_prefix="doc:"
    ).split(build_document([TextSegment(text="abcdefghijk")]))
    assert all(chunk.unit_count == len("doc:" + chunk.text) <= 10 for chunk in result)
    assert result[0].embedding_text == result[0].text
