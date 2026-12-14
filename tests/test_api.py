"""API + 真实 ORM 的模拟集成测试；不连接真实 Milvus 或千问服务。"""

import asyncio
import io
import json

import pytest
from docx import Document as DocxDocument
from sqlalchemy import select

from app.core.middleware import BodyLimitMiddleware
from app.infrastructure.chunking.splitter import TextSplitter
from app.models.entities import DocumentChunk, IngestionRequest


def upload(client, kb_id, content="报销需要提交发票和审批单。", name="guide.txt", key="upload-key"):
    if isinstance(content, str):
        content = content.encode("utf-8")
    return client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={"file": (name, content, "application/octet-stream")},
        headers={"Idempotency-Key": key},
    )


def retrieve(client, kb_id, **overrides):
    return client.post(
        f"/api/v1/knowledge-bases/{kb_id}/retrievals",
        json={"question": "报销需要哪些材料？", "top_n": 5, **overrides},
    )


def test_full_upload_retrieve_generate_question_source_and_delete_flow(client, runtime, kb_id):
    text = "报销需要提交发票和审批单。"
    response = upload(client, kb_id, text)
    assert response.status_code == 201, response.text
    uploaded = response.json()
    doc_id = uploaded["document_id"]
    assert isinstance(doc_id, str)
    assert uploaded["status"] == "ready"
    assert uploaded["chunk_count"] == uploaded["unique_chunk_count"] == 1
    assert uploaded["raw_chunk_count"] == 1
    assert response.headers["Idempotency-Key"] == "upload-key"
    assert uploaded["request_id"] == response.headers["X-Request-ID"]
    assert runtime.writer.verify_calls == [(int(uploaded["document_version_id"]), 1)]

    with runtime.session_factory() as session:
        stored_chunk = session.scalar(select(DocumentChunk))
        assert stored_chunk.milvus_id == 9_007_199_254_740_993

    found_response = retrieve(client, kb_id)
    assert found_response.status_code == 200, found_response.text
    found = found_response.json()
    assert found["returned_count"] == 1
    hit = found["items"][0]
    assert hit["text"] == text
    assert hit["document_id"] == doc_id
    assert hit["rank"] == 1
    assert hit["score_type"] == "rrf"
    assert "embedding_fingerprint" not in hit
    assert "collection_name" not in hit
    assert "dense_vector" not in hit
    assert "milvus_id" not in hit
    assert hit["locations"]

    generation = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/answers",
        json={"question": "报销需要哪些材料？", "chunk_keys": [hit["chunk_key"]]},
    )
    assert generation.status_code == 200, generation.text
    result = generation.json()
    assert result["insufficient_evidence"] is False
    assert result["citations"][0]["chunk_key"] == hit["chunk_key"]
    assert result["citations"][0]["excerpt"] == text

    answer = client.post(f"/api/v1/knowledge-bases/{kb_id}/questions", json={"question": "报销需要什么？"})
    assert answer.status_code == 200, answer.text
    assert answer.json()["retrieval_ms"] is not None
    assert len(runtime.chat.calls) == 2

    source = client.get(f"/api/v1/knowledge-bases/{kb_id}/documents/{doc_id}/source")
    assert source.status_code == 200
    assert source.content.decode("utf-8") == text
    listing = client.get(f"/api/v1/knowledge-bases/{kb_id}/documents").json()
    assert listing["items"][0]["document_id"] == doc_id

    deleted = client.delete(f"/api/v1/knowledge-bases/{kb_id}/documents/{doc_id}")
    assert deleted.status_code == 204, deleted.text
    assert not runtime.writer.records
    assert retrieve(client, kb_id).json()["items"] == []
    stale = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/answers",
        json={"question": "问题", "chunk_keys": [hit["chunk_key"]]},
    )
    assert stale.status_code == 409
    assert stale.json()["error"]["code"] == "CONTEXT_STALE"
    assert client.get(f"/api/v1/knowledge-bases/{kb_id}/documents/{doc_id}/source").status_code == 404
    assert client.delete(f"/api/v1/knowledge-bases/{kb_id}/documents/{doc_id}").status_code == 204


def test_different_idempotency_keys_map_to_same_file_without_reembedding(client, runtime, kb_id):
    first = upload(client, kb_id, key="key-a")
    second = upload(client, kb_id, key="key-b")
    assert first.status_code == 201
    assert second.status_code == 200, second.text
    assert second.json()["reused"] is True
    assert first.json()["document_id"] == second.json()["document_id"]
    assert len(runtime.embedding.document_calls) == 1
    assert len(runtime.writer.insert_calls) == 1
    for key in ("key-a", "key-b"):
        result = client.get(
            f"/api/v1/knowledge-bases/{kb_id}/documents", params={"idempotency_key": key}
        ).json()
        assert result["request_status"] == "completed"
        assert result["items"][0]["document_id"] == first.json()["document_id"]
    with runtime.session_factory() as session:
        assert len(session.scalars(select(IngestionRequest)).all()) == 2


def test_reusing_key_with_different_file_is_conflict(client, runtime, kb_id):
    assert upload(client, kb_id, "第一份文件", key="same-key").status_code == 201
    conflict = upload(client, kb_id, "另一份不同文件", key="same-key")
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"
    assert len(runtime.embedding.document_calls) == 1


def test_repeated_chunks_store_one_vector_and_keep_all_occurrences(client, runtime, kb_id):
    config = runtime.settings.model_copy(update={"chunk_size_chars": 8, "chunk_overlap_chars": 0})
    runtime.upload.splitter = TextSplitter(config)
    repeated = "报销需提交发票。"
    response = upload(client, kb_id, repeated + "\n\n" + repeated)
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["raw_chunk_count"] == 2
    assert body["unique_chunk_count"] == 1
    assert body["duplicate_chunk_count"] == 1
    assert len(runtime.writer.records) == 1
    found = retrieve(client, kb_id).json()["items"]
    assert len(found) == 1
    assert len(found[0]["locations"]) == 2
    assert {location["occurrence_index"] for location in found[0]["locations"]} == {0, 1}


def test_same_chunk_in_different_documents_keeps_separate_lifecycles(client, runtime, kb_id):
    config = runtime.settings.model_copy(update={"chunk_size_chars": 8, "chunk_overlap_chars": 0})
    runtime.upload.splitter = TextSplitter(config)
    repeated = "报销需提交发票。"
    first = upload(client, kb_id, repeated, key="first-source").json()
    second = upload(client, kb_id, repeated + "\n\n" + "附件需完整。", key="second-source").json()
    copies = [record for record in runtime.writer.records.values() if record["text"] == repeated]
    assert len(copies) == 2
    assert len({record["document_version_id"] for record in copies}) == 2
    assert (
        client.delete(f"/api/v1/knowledge-bases/{kb_id}/documents/{first['document_id']}").status_code == 204
    )
    remaining = retrieve(client, kb_id, document_ids=[second["document_id"]]).json()["items"]
    assert any(hit["text"] == repeated for hit in remaining)
    assert {hit["document_id"] for hit in remaining} == {second["document_id"]}


def test_actual_file_limit_is_separate_from_total_body_limit(client, runtime, kb_id):
    response = upload(client, kb_id, b"a" * (1024 * 1024 + 1), name="oversized.txt")
    assert response.status_code == 413, response.text
    assert response.json()["error"]["code"] == "FILE_TOO_LARGE"
    assert not runtime.embedding.document_calls
    assert not list((runtime.settings.upload_dir / "tmp").glob("*"))


@pytest.mark.parametrize(
    ("content", "name", "expected_status", "expected_code"),
    [
        (b"", "empty.txt", 422, "EMPTY_FILE"),
        (b"    \n\t", "blank.txt", 422, "EMPTY_DOCUMENT"),
        (b"some text", "unsafe.exe", 415, "UNSUPPORTED_FILE_TYPE"),
        (b"not a PDF", "false.pdf", 415, "UNSUPPORTED_FILE_TYPE"),
        (b"not a DOCX", "false.docx", 415, "UNSUPPORTED_FILE_TYPE"),
    ],
)
def test_file_errors_have_consistent_error_envelope(
    client, runtime, kb_id, content, name, expected_status, expected_code
):
    response = upload(client, kb_id, content, name)
    assert response.status_code == expected_status, response.text
    assert response.json()["error"]["code"] == expected_code
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    assert not runtime.embedding.document_calls


def test_valid_markdown_docx_and_pdf_use_real_parsers(client, kb_id):
    markdown = upload(client, kb_id, "# 指南\n\n保留标题和正文。", "guide.md", "md-key")
    assert markdown.status_code == 201, markdown.text
    doc = DocxDocument()
    doc.add_heading("报销指南", level=1)
    doc.add_paragraph("准备发票。")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "字段"
    table.rows[0].cells[1].text = "说明"
    memory = io.BytesIO()
    doc.save(memory)
    docx = upload(client, kb_id, memory.getvalue(), "guide.docx", "docx-key")
    assert docx.status_code == 201, docx.text

    import pymupdf

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Expense policy requires invoices.")
        pdf_response = upload(client, kb_id, pdf.tobytes(), "guide.pdf", "pdf-key")
    assert pdf_response.status_code == 201, pdf_response.text


@pytest.mark.parametrize("top_n", [0, 21, True, "5"])
def test_invalid_top_n_is_rejected(client, kb_id, top_n):
    response = retrieve(client, kb_id, top_n=top_n)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


@pytest.mark.parametrize("question", ["", "   ", "a" * 4001])
def test_invalid_question_is_rejected(client, kb_id, question):
    response = retrieve(client, kb_id, question=question)
    assert response.status_code == 422


def test_generation_rejects_client_context_and_invalid_chunk_key(client, kb_id):
    for payload in (
        {"question": "问题", "chunk_keys": [], "context": "伪造知识库内容-secret"},
        {"question": "问题", "chunk_keys": ["not-a-valid-chunk-key"]},
    ):
        response = client.post(f"/api/v1/knowledge-bases/{kb_id}/answers", json=payload)
        assert response.status_code == 422
        assert "伪造知识库内容-secret" not in response.text


def test_unknown_context_is_not_sent_to_chat(client, runtime, kb_id):
    response = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/answers",
        json={"question": "问题", "chunk_keys": ["f" * 64]},
    )
    assert response.status_code == 409
    assert not runtime.chat.calls


def test_foreign_knowledge_base_is_not_accessible(client, runtime, kb_id):
    foreign = runtime.repository.create_kb("其他用户的知识库", owner_id=999)
    for response in (
        upload(client, foreign["id"]),
        retrieve(client, foreign["id"]),
        client.get(f"/api/v1/knowledge-bases/{foreign['id']}/documents"),
        client.post(
            f"/api/v1/knowledge-bases/{foreign['id']}/answers",
            json={"question": "问题", "chunk_keys": []},
        ),
    ):
        assert response.status_code == 404, response.text
    assert not runtime.embedding.document_calls
    assert not runtime.chat.calls


def test_foreign_document_scope_is_rejected(client, kb_id):
    second_kb = client.post("/api/v1/knowledge-bases", json={"name": "第二知识库"}).json()["id"]
    other_doc = upload(client, second_kb).json()["document_id"]
    response = retrieve(client, kb_id, document_ids=[other_doc])
    assert response.status_code == 404


def test_document_filter_and_dense_mode_are_applied(client, runtime, kb_id):
    upload(client, kb_id, "第一文档的内容。", key="doc-a")
    second = upload(client, kb_id, "第二文档的内容。", key="doc-b").json()
    response = retrieve(client, kb_id, document_ids=[second["document_id"]], mode="dense")
    assert response.status_code == 200, response.text
    items = response.json()["items"]
    assert items and {item["document_id"] for item in items} == {second["document_id"]}
    assert all(item["score_type"] == "cosine" for item in items)
    assert runtime.retriever.calls[-1]["scope"].version_ids == [int(second["document_version_id"])]


def test_empty_scope_and_no_hits_do_not_make_external_chat_calls(client, runtime, kb_id):
    empty = client.post(f"/api/v1/knowledge-bases/{kb_id}/questions", json={"question": "未知问题"})
    assert empty.status_code == 200, empty.text
    assert empty.json()["insufficient_evidence"] is True
    assert not runtime.embedding.query_calls
    assert not runtime.chat.calls
    upload(client, kb_id)
    runtime.retriever.return_empty = True
    no_hits = client.post(f"/api/v1/knowledge-bases/{kb_id}/questions", json={"question": "未知问题"})
    assert no_hits.status_code == 200
    assert no_hits.json()["insufficient_evidence"] is True
    assert len(runtime.embedding.query_calls) == 1
    assert not runtime.chat.calls


def test_health_and_request_ids(client):
    live = client.get("/api/v1/health/live")
    ready = client.get("/api/v1/health/ready")
    assert live.status_code == ready.status_code == 200
    assert live.headers["X-Request-ID"] != ready.headers["X-Request-ID"]


@pytest.mark.parametrize("has_length", [False, True])
def test_request_body_limit_runs_before_downstream_parser(tmp_path, has_length):
    downstream_calls = []
    sent = []
    incoming = [
        {"type": "http.request", "body": b"123456", "more_body": True},
        {"type": "http.request", "body": b"789012", "more_body": False},
    ]

    async def downstream(scope, receive, send):
        downstream_calls.append(scope)

    async def receive():
        return incoming.pop(0) if incoming else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    middleware = BodyLimitMiddleware(downstream, max_bytes=10, temp_dir=str(tmp_path / "bodies"))
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/upload",
        "headers": [(b"content-length", b"12")] if has_length else [],
        "state": {"request_id": "limited-request"},
    }
    asyncio.run(middleware(scope, receive, send))
    assert not downstream_calls
    assert sent[0]["status"] == 413
    assert json.loads(sent[1]["body"])["error"]["code"] == "FILE_TOO_LARGE"
    assert not list((tmp_path / "bodies").glob("*"))


def test_request_body_at_limit_is_replayed_without_loss(tmp_path):
    consumed = []
    sent = []
    incoming = [
        {"type": "http.request", "body": b"12345", "more_body": True},
        {"type": "http.request", "body": b"67890", "more_body": False},
    ]

    async def receive():
        return incoming.pop(0) if incoming else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    async def downstream(scope, receive, send):
        while True:
            message = await receive()
            consumed.append(message["body"])
            if not message["more_body"]:
                break
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    middleware = BodyLimitMiddleware(downstream, max_bytes=10, temp_dir=str(tmp_path / "bodies"))
    scope = {"type": "http", "method": "POST", "path": "/upload", "headers": [], "state": {}}
    asyncio.run(middleware(scope, receive, send))
    assert b"".join(consumed) == b"1234567890"
    assert sent[0]["status"] == 204
