"""真实事务状态 + 外部服务替身，验证失败时不会发布半成品或误删已发布内容。"""

import hashlib

import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from app.core.exceptions import DomainError
from app.models.entities import Document, DocumentVersion
from app.repositories.document_repository import retry_transaction


def upload(client, kb_id, key="attempt", text="差旅报销需要发票和审批单。"):
    return client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={"file": ("policy.txt", text.encode(), "text/plain")},
        headers={"Idempotency-Key": key},
    )


def reserve(runtime, kb_id, key):
    return runtime.repository.reserve(
        kb_id=int(kb_id),
        owner_id=1,
        file_name="pending.txt",
        file_hash=hashlib.sha256(b"pending").hexdigest(),
        pipeline=runtime.upload.pipeline,
        profile=runtime.embedding.profile,
        collection_name=runtime.settings.milvus_collection,
        idempotency_key=key,
    )


def first_version(runtime):
    with runtime.session_factory() as session:
        return session.scalar(select(DocumentVersion).order_by(DocumentVersion.id))


def broken_commit():
    return OperationalError("COMMIT", None, OSError("connection lost"))


def test_embedding_failure_is_not_published_and_temp_is_removed(client, runtime, kb_id, monkeypatch):
    def fail(*args, **kwargs):
        raise DomainError("EMBEDDING_CALL_FAILED", "向量服务失败", 502)

    monkeypatch.setattr(runtime.embedding, "embed_documents", fail)
    response = upload(client, kb_id)
    assert response.status_code == 502
    assert response.json()["error"]["stage"] == "embedding"
    version = first_version(runtime)
    assert version.status == "failed"
    assert not runtime.writer.records
    assert not list((runtime.settings.upload_dir / "tmp").glob("*"))
    found = client.post(f"/api/v1/knowledge-bases/{kb_id}/retrievals", json={"question": "报销"})
    assert found.json()["items"] == []
    assert not runtime.embedding.query_calls


def test_unknown_insert_is_cleaned_without_replaying(client, runtime, kb_id, monkeypatch):
    original = runtime.writer.insert_chunks

    def uncertain(*args, **kwargs):
        original(*args, **kwargs)
        raise DomainError("MILVUS_UNAVAILABLE", "写入结果未知", 503)

    monkeypatch.setattr(runtime.writer, "insert_chunks", uncertain)
    assert upload(client, kb_id).status_code == 503
    assert len(runtime.writer.insert_calls) == 1
    assert not runtime.writer.records
    assert first_version(runtime).status == "failed"


def test_cleanup_services_fail_independently_and_remain_invisible(client, runtime, kb_id, monkeypatch):
    original = runtime.writer.insert_chunks

    def uncertain(*args, **kwargs):
        original(*args, **kwargs)
        raise DomainError("MILVUS_UNAVAILABLE", "写入结果未知", 503)

    def delete_fails(*args, **kwargs):
        raise DomainError("MILVUS_UNAVAILABLE", "清理暂不可用", 503)

    monkeypatch.setattr(runtime.writer, "insert_chunks", uncertain)
    monkeypatch.setattr(runtime.writer, "delete_version", delete_fails)
    assert upload(client, kb_id).status_code == 503
    version = first_version(runtime)
    assert version.status == "failed" and version.stage == "cleanup_pending"
    assert version.file_path is None
    assert not list((runtime.settings.upload_dir / "originals").rglob("source.*"))
    assert runtime.writer.records  # 残留允许存在，但绝不加入发布清单。
    found = client.post(f"/api/v1/knowledge-bases/{kb_id}/retrievals", json={"question": "报销"})
    assert found.json()["items"] == []


def test_successful_commit_with_lost_reply_preserves_vectors(client, runtime, kb_id, monkeypatch):
    original = runtime.repository.publish

    def uncertain(version_id):
        original(version_id)
        raise broken_commit()

    monkeypatch.setattr(runtime.repository, "publish", uncertain)
    result = upload(client, kb_id)
    assert result.status_code == 201, result.text
    assert result.json()["status"] == "ready"
    assert runtime.writer.records and not runtime.writer.deleted_versions
    assert upload(client, kb_id).status_code == 200


def test_unknown_publication_preserves_file_and_vectors(client, runtime, kb_id, monkeypatch):
    def uncertain(version_id):
        raise broken_commit()

    monkeypatch.setattr(runtime.repository, "publish", uncertain)
    monkeypatch.setattr(runtime.repository, "publication_state", lambda _: "unknown")
    response = upload(client, kb_id)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "PUBLICATION_UNKNOWN"
    version = first_version(runtime)
    assert version.status == "processing"
    assert runtime.storage.resolve(version.file_path).is_file()
    assert runtime.writer.records and not runtime.writer.deleted_versions


def test_definitely_unpublished_commit_failure_is_compensated(client, runtime, kb_id, monkeypatch):
    def failed(version_id):
        raise broken_commit()

    monkeypatch.setattr(runtime.repository, "publish", failed)
    assert upload(client, kb_id).status_code == 503
    assert first_version(runtime).status == "failed"
    assert not runtime.writer.records


def test_late_failure_does_not_cancel_new_attempt(runtime, kb_id):
    first = reserve(runtime, kb_id, "old")
    assert runtime.repository.fail(first.version_id, "TEST_FAILURE")
    second = reserve(runtime, kb_id, "new")
    assert first.version_id != second.version_id
    assert runtime.repository.fail(first.version_id, "LATE_FAILURE")
    runtime.repository.stage(second.version_id, "embedding")
    with runtime.session_factory() as session:
        assert session.get(Document, second.document_id).status == "processing"
        assert session.get(DocumentVersion, second.version_id).stage == "embedding"


def test_concurrent_duplicate_key_mapping_survives_409(runtime, kb_id):
    first = reserve(runtime, kb_id, "first-key")
    with pytest.raises(DomainError, match="正在处理"):
        reserve(runtime, kb_id, "second-key")
    lookup = runtime.repository.list_documents(int(kb_id), 1, key="second-key")
    assert lookup["items"][0]["document_id"] == str(first.document_id)
    assert lookup["request_status"] == "processing"


def test_processing_document_cannot_be_physically_deleted(client, runtime, kb_id):
    pending = reserve(runtime, kb_id, "pending-delete")
    response = client.delete(f"/api/v1/knowledge-bases/{kb_id}/documents/{pending.document_id}")
    assert response.status_code == 409
    assert not runtime.writer.deleted_versions
    runtime.repository.stage(pending.version_id, "embedding")


def test_duplicate_autoid_rows_fail_verification(client, runtime, kb_id, monkeypatch):
    original = runtime.writer.insert_chunks

    def duplicate(version_id, records, **kwargs):
        ids = original(version_id, records, **kwargs)
        runtime.writer.records[runtime.writer.next_id] = dict(records[0])
        runtime.writer.next_id += 1
        return ids

    monkeypatch.setattr(runtime.writer, "insert_chunks", duplicate)
    response = upload(client, kb_id)
    assert response.status_code == 502
    assert first_version(runtime).status == "failed"
    assert not runtime.writer.records


def test_retry_after_failed_upload_uses_new_version(client, runtime, kb_id, monkeypatch):
    original = runtime.embedding.embed_documents

    def fail(*args, **kwargs):
        raise DomainError("EMBEDDING_CALL_FAILED", "暂时失败", 502)

    monkeypatch.setattr(runtime.embedding, "embed_documents", fail)
    assert upload(client, kb_id, "same-key").status_code == 502
    failed_id = first_version(runtime).id
    monkeypatch.setattr(runtime.embedding, "embed_documents", original)
    result = upload(client, kb_id, "same-key")
    assert result.status_code == 201
    assert int(result.json()["document_version_id"]) != failed_id


def test_known_deadlocks_are_retried_but_unknown_commits_are_not():
    calls = []

    @retry_transaction
    def operation():
        calls.append(1)
        if len(calls) < 3:
            raise OperationalError("SELECT", None, Exception(1213, "deadlock"))
        return "ok"

    assert operation() == "ok" and len(calls) == 3
    calls.clear()

    @retry_transaction
    def unknown():
        calls.append(1)
        raise broken_commit()

    with pytest.raises(OperationalError):
        unknown()
    assert len(calls) == 1
