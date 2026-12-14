"""删除先撤销检索资格，保留可重试的元数据状态。"""

from app.core.exceptions import DomainError


class DocumentService:
    def __init__(self, settings, repository, storage, writer):
        self.settings = settings
        self.repo = repository
        self.storage = storage
        self.writer = writer

    def delete(self, owner_id, kb_id, document_id):
        versions = self.repo.begin_delete(kb_id, owner_id, document_id)
        for version_id, collection, path in versions:
            if collection != self.settings.milvus_collection:
                raise DomainError(
                    "COLLECTION_SCHEMA_MISMATCH", "文档包含其他 collection 的版本，需用对应配置清理", 503
                )
            self.writer.delete_version(version_id)
            if path:
                self.storage.cleanup(path)
        self.repo.finish_delete(kb_id, owner_id, document_id)

    def source(self, owner_id, kb_id, document_id, version_id=None):
        path, name = self.repo.source(kb_id, owner_id, document_id, version_id)
        resolved = self.storage.resolve(path)
        if not resolved.is_file():
            raise DomainError("SOURCE_NOT_FOUND", "原文件不存在", 404)
        return resolved, name
