"""生成和引用输出，授权的原文来自 ContextService。"""

import time

from app.core.exceptions import DomainError


class GenerationService:
    def __init__(self, settings, context_service, chat):
        self.settings = settings
        self.contexts = context_service
        self.chat = chat

    def generate(self, owner_id, kb_id, question, chunk_keys, deadline=None):
        start = time.monotonic()
        deadline = deadline or start + self.settings.request_timeout_seconds
        if not question.strip() or len(question) > self.settings.max_question_chars:
            raise DomainError("INVALID_QUESTION", "问题为空或超过长度上限", 422)
        rows = self.contexts.resolve(owner_id, kb_id, chunk_keys)
        contexts, sources = self.contexts.prepare(rows)
        result = self.chat.generate(question, contexts, deadline=deadline)
        # 生成期间文档可能被删除或替换，返回前再次确认所用来源仍可访问。
        if sources:
            self.contexts.resolve(owner_id, kb_id, [row["chunk_key"] for row in sources.values()])
        citations = []
        for citation_id in result.citation_ids:
            if citation_id not in sources:
                raise DomainError("LLM_OUTPUT_INVALID", "回答包含无效引用", 502)
            row = sources[citation_id]
            citations.append(
                {
                    "citation_id": citation_id,
                    **{
                        key: row[key]
                        for key in (
                            "chunk_key",
                            "document_id",
                            "document_version_id",
                            "file_name",
                            "heading",
                            "page_start",
                            "page_end",
                            "locations",
                        )
                    },
                    "excerpt": row["text"][:600],
                }
            )
        return {
            "answer": result.answer,
            "citations": citations,
            "insufficient_evidence": result.insufficient_evidence,
            "model": self.settings.qwen_chat_model,
            "usage": result.usage,
            "elapsed_ms": round((time.monotonic() - start) * 1000),
        }
