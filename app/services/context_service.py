"""所有生成上下文从服务端重新读取并授权，客户端只可传递片段键。"""

import json

from app.core.exceptions import DomainError


class ContextService:
    def __init__(self, settings, repository, profile):
        self.settings = settings
        self.repo = repository
        self.profile = profile

    def resolve(self, owner_id, kb_id, keys):
        if len(keys) > self.settings.max_context_chunks:
            raise DomainError("TOO_MANY_CONTEXTS", "上下文数量超过上限", 422)
        rows = self.repo.resolve_chunks(kb_id, owner_id, keys)
        for row in rows:
            if (
                row["embedding_fingerprint"] != self.profile.fingerprint
                or row["collection_name"] != self.settings.milvus_collection
            ):
                raise DomainError(
                    "COLLECTION_SCHEMA_MISMATCH", "文档模型配置与当前服务不一致，请完成迁移", 503
                )
        return rows

    def prepare(self, rows):
        contexts = []
        sources = {}
        cost = 0
        for row in rows:
            # 不借用 Embedding tokenizer 冒充聊天计数。UTF-8 字节作为保守预算，
            # 只取完整片段，避免截断引用后仍显示未发送给模型的证据。
            citation_id = len(contexts) + 1
            context = {
                "citation_id": citation_id,
                "text": row["text"],
                "file_name": row["file_name"],
                "heading": row["heading"],
            }
            size = len(json.dumps(context, ensure_ascii=False).encode("utf-8"))
            if cost + size > self.settings.context_max_tokens:
                continue
            contexts.append(context)
            sources[citation_id] = row
            cost += size
        if rows and not contexts:
            raise DomainError(
                "CONTEXT_BUDGET_EXCEEDED", "上下文预算不足以容纳一个完整片段，请调整切片或预算", 422
            )
        return contexts, sources
