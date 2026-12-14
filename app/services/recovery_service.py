"""显式维护命令使用的幂等补偿；不增加后台队列或定时任务。"""

from app.core.exceptions import DomainError


class RecoveryService:
    def __init__(self, settings, repository, storage, writer):
        self.settings = settings
        self.repo = repository
        self.storage = storage
        self.writer = writer

    def reconcile(self, older_than: float, *, apply=False):
        minimum = self.settings.upload_timeout_seconds + 2 * self.settings.milvus_timeout_seconds
        if older_than <= minimum:
            raise DomainError("INVALID_RECOVERY_AGE", "恢复时间阈值必须大于上传总时限及 RPC 余量", 422)
        results = []
        for version in self.repo.recovery_versions(older_than):
            result = {"version_id": str(version.id), "action": "would_clean"}
            if version.collection_name != self.settings.milvus_collection:
                result["action"] = "skipped_collection_mismatch"
            elif apply:
                try:
                    state = self.repo.publication_state(version.id)
                    if state != "unpublished":
                        result["action"] = "skipped_publication_" + state
                    elif self.repo.fail(version.id, version.error_code or "EXPIRED_UPLOAD"):
                        vector_done = file_done = False
                        try:
                            self.writer.delete_version(version.id)
                            self.repo.clear_failed_chunks(version.id)
                            vector_done = True
                        except Exception:
                            pass
                        try:
                            self.storage.cleanup(version.file_path)
                            file_done = True
                        except Exception:
                            pass
                        self.repo.cleanup_result(version.id, vector_done and file_done, file_done)
                        result["action"] = "cleaned" if vector_done and file_done else "cleanup_pending"
                    else:
                        result["action"] = "skipped_publication_changed"
                except Exception:
                    result["action"] = "needs_retry"
            results.append(result)
        return results
