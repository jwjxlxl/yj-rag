"""复用检索和生成服务，不通过内部 HTTP 重复一套业务。"""

import time


class QAService:
    def __init__(self, settings, retrieval, generation):
        self.settings = settings
        self.retrieval = retrieval
        self.generation = generation

    def answer(self, owner_id, kb_id, question, top_n=8, document_ids=None):
        deadline = time.monotonic() + self.settings.request_timeout_seconds
        found = self.retrieval.retrieve(owner_id, kb_id, question, top_n, document_ids, deadline=deadline)
        answer = self.generation.generate(
            owner_id, kb_id, question, [item["chunk_key"] for item in found["items"]], deadline=deadline
        )
        answer["retrieval_ms"] = found["elapsed_ms"]
        return answer
