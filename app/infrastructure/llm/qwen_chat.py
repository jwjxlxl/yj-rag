"""千问在线回答适配器，检查 JSON 格式及引用编号。"""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx

from app.core.config import Settings
from app.core.exceptions import DomainError
from app.infrastructure.llm.http_transport import JsonHttpTransport
from app.models.domain import ChatResult

INSUFFICIENT_ANSWER = "知识库中没有足够的信息回答该问题"


class QwenChatProvider:
    """用结构化资料构建消息，引用有效性检查不等于事实蕴含验证。"""

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.model = settings.qwen_chat_model
        self.temperature = settings.qwen_chat_temperature
        self.max_output_tokens = settings.qwen_chat_max_output_tokens
        self.system_prompt = (
            Path(__file__).resolve().parent.parent / "prompts" / "grounded_answer.txt"
        ).read_text(encoding="utf-8")
        self.transport = JsonHttpTransport(
            url=settings.qwen_chat_url,
            api_key=settings.qwen_chat_api_key.get_secret_value(),
            timeout=settings.qwen_chat_timeout_seconds,
            error_code="LLM_CALL_FAILED",
            error_message="回答模型服务调用失败",
            response_error_code="LLM_OUTPUT_INVALID",
            retries=settings.model_max_retries,
            backoff_seconds=settings.model_retry_backoff_seconds,
            client=client,
        )

    def close(self) -> None:
        self.transport.close()

    def generate(self, question: str, contexts: list[dict], *, deadline: float | None = None) -> ChatResult:
        if not isinstance(question, str) or not question.strip():
            raise DomainError("INVALID_QUESTION", "问题不能为空", 422)
        if not contexts:
            return ChatResult(INSUFFICIENT_ANSWER, [], True)
        allowed_ids = self._validate_contexts(contexts)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {"question": question, "reference_material": contexts},
                    ensure_ascii=False,
                ),
            },
        ]
        body = self.transport.post_json(
            {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_output_tokens,
                "response_format": {"type": "json_object"},
            },
            deadline=deadline,
        )
        return self._decode(body, allowed_ids)

    @staticmethod
    def _validate_contexts(contexts: list[dict]) -> set[int]:
        ids: set[int] = set()
        for context in contexts:
            citation_id = context.get("citation_id") if isinstance(context, dict) else None
            text = context.get("text") if isinstance(context, dict) else None
            if (
                isinstance(citation_id, bool)
                or not isinstance(citation_id, int)
                or citation_id <= 0
                or citation_id in ids
                or not isinstance(text, str)
                or not text.strip()
            ):
                raise DomainError("INVALID_CONTEXT", "服务端上下文格式无效", 500)
            ids.add(citation_id)
        return ids

    @staticmethod
    def _decode(body: dict, allowed_ids: set[int]) -> ChatResult:
        invalid = DomainError("LLM_OUTPUT_INVALID", "回答模型输出未通过格式或引用校验", 502)
        try:
            choices = body["choices"]
            if not isinstance(choices, list) or not choices:
                raise invalid
            choice = choices[0]
            if choice.get("finish_reason") not in (None, "stop"):
                raise invalid
            content = choice["message"]["content"]
            if not isinstance(content, str):
                raise invalid
            result = json.loads(content)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            raise invalid from None
        if not isinstance(result, dict) or set(result) != {"answer", "citation_ids", "insufficient_evidence"}:
            raise invalid
        answer = result["answer"]
        citations = result["citation_ids"]
        insufficient = result["insufficient_evidence"]
        if (
            not isinstance(answer, str)
            or not answer.strip()
            or not isinstance(insufficient, bool)
            or not isinstance(citations, list)
            or any(isinstance(cid, bool) or not isinstance(cid, int) for cid in citations)
            or len(citations) != len(set(citations))
            or not set(citations).issubset(allowed_ids)
        ):
            raise invalid
        inline_ids = {int(value) for value in re.findall(r"\[(\d+)\]", answer)}
        if insufficient:
            if citations or inline_ids:
                raise invalid
            # 证据不足分支不给模型机会夹带资料之外的事实。
            return ChatResult(INSUFFICIENT_ANSWER, [], True, _safe_usage(body.get("usage")))
        if not citations or inline_ids != set(citations):
            raise invalid
        return ChatResult(answer.strip(), citations, False, _safe_usage(body.get("usage")))


def _safe_usage(raw: object) -> dict:
    if not isinstance(raw, dict):
        return {}
    return {
        key: value
        for key, value in raw.items()
        if key in {"prompt_tokens", "completion_tokens", "total_tokens"}
        and isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
    }
