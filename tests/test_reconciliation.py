from datetime import timedelta
from pathlib import Path

import pytest

from app.core.exceptions import DomainError
from app.models.entities import DocumentVersion, utcnow
from app.services.recovery_service import RecoveryService
from test_failure_recovery import reserve


def service(runtime):
    return RecoveryService(runtime.settings, runtime.repository, runtime.storage, runtime.writer)


def test_preview_does_not_change_expired_version(runtime, kb_id):
    pending = reserve(runtime, kb_id, "expired-preview")
    with runtime.session_factory.begin() as session:
        version = session.get(DocumentVersion, pending.version_id)
        version.created_at = utcnow() - timedelta(hours=1)
    result = service(runtime).reconcile(600)
    assert result == [{"version_id": str(pending.version_id), "action": "would_clean"}]
    assert runtime.repository.publication_state(pending.version_id) == "unpublished"
    with runtime.session_factory() as session:
        assert session.get(DocumentVersion, pending.version_id).status == "processing"


def test_recovery_is_repeatable_and_cleans_registered_original(runtime, kb_id):
    pending = reserve(runtime, kb_id, "expired-apply")
    path = runtime.settings.upload_dir / "originals" / "recover.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("expired original", encoding="utf-8")
    with runtime.session_factory.begin() as session:
        version = session.get(DocumentVersion, pending.version_id)
        version.created_at = utcnow() - timedelta(hours=1)
        version.file_path = str(path)
    result = service(runtime).reconcile(600, apply=True)
    assert result[0]["action"] == "cleaned"
    assert not Path(path).exists()
    assert service(runtime).reconcile(600, apply=True) == []


def test_recovery_will_not_touch_recent_uploads(runtime, kb_id):
    reserve(runtime, kb_id, "recent")
    assert service(runtime).reconcile(600, apply=True) == []
    with pytest.raises(DomainError, match="阈值"):
        service(runtime).reconcile(10, apply=True)
