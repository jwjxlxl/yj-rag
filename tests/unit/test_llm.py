"""受限生成的 HTTP 与结构校验测试，不调用任何真实在线模型。"""

import json

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import DomainError
from app.infrastructure.llm.qwen_chat import INSUFFICIENT_ANSWER, QwenChatProvider


def settings():
    return Settings(
        _env_file=None,
        qwen_chat_url="https://models.example/v1/chat/completions",
        qwen_chat_api_key="test-key",
        model_retry_backoff_seconds=0,
    )


def response_for(result, **kwargs):
    return httpx.Response(
        200,
        json={
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(result)}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            **kwargs,
        },
    )


CONTEXTS = [{"citation_id": 1, "text": "报销需要发票。", "chunk_key": "example-key"}]
VALID = {"answer": "报销需要发票。[1]", "citation_ids": [1], "insufficient_evidence": False}


def test_builds_grounded_json_prompt_and_returns_valid_citations():
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-key"
        assert payload["response_format"] == {"type": "json_object"}
        assert payload["messages"][0]["role"] == "system"
        material = json.loads(payload["messages"][1]["content"])
        assert material["reference_material"] == CONTEXTS
        return response_for(VALID)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = QwenChatProvider(settings(), client)
        result = provider.generate("报销需要什么？", CONTEXTS)
    assert result.answer == VALID["answer"]
    assert result.citation_ids == [1]
    assert result.insufficient_evidence is False
    assert result.usage["total_tokens"] == 15
    assert len(requests) == 1


def test_no_context_means_no_model_call():
    requests = []
    with httpx.Client(transport=httpx.MockTransport(lambda request: requests.append(request))) as client:
        result = QwenChatProvider(settings(), client).generate("问题", [])
    assert result.answer == INSUFFICIENT_ANSWER
    assert result.insufficient_evidence is True
    assert result.citation_ids == []
    assert not requests


@pytest.mark.parametrize(
    "result",
    [
        {**VALID, "citation_ids": [999]},
        {**VALID, "citation_ids": [True]},
        {**VALID, "citation_ids": [1, 1]},
        {**VALID, "citation_ids": []},
        {**VALID, "answer": "无来源的事实"},
        {**VALID, "answer": "错误的引用[2]"},
        {**VALID, "answer": "   "},
        {**VALID, "insufficient_evidence": "false"},
        {**VALID, "insufficient_evidence": True},
        {**VALID, "extra": "不允许的扩展字段"},
        [VALID],
    ],
)
def test_rejects_malformed_or_fabricated_citations(result):
    with httpx.Client(transport=httpx.MockTransport(lambda _: response_for(result))) as client:
        with pytest.raises(DomainError) as error:
            QwenChatProvider(settings(), client).generate("问题", CONTEXTS)
    assert error.value.code == "LLM_OUTPUT_INVALID"


def test_insufficient_result_cannot_append_unverified_facts():
    result = {
        "answer": "没有信息，不过我猜测一些事实。",
        "citation_ids": [],
        "insufficient_evidence": True,
    }
    with httpx.Client(transport=httpx.MockTransport(lambda _: response_for(result))) as client:
        decoded = QwenChatProvider(settings(), client).generate("问题", CONTEXTS)
    assert decoded.answer == INSUFFICIENT_ANSWER


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"choices": []},
        {"choices": [{"message": {"content": "not-json"}}]},
        {"choices": [{"message": {"content": None}}]},
        {"choices": [{"finish_reason": "length", "message": {"content": json.dumps(VALID)}}]},
    ],
)
def test_invalid_upstream_structure_is_output_error(body):
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))) as client:
        with pytest.raises(DomainError) as error:
            QwenChatProvider(settings(), client).generate("问题", CONTEXTS)
    assert error.value.code == "LLM_OUTPUT_INVALID"


def test_upstream_failure_is_not_reported_as_insufficient_evidence():
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(401))) as client:
        with pytest.raises(DomainError) as error:
            QwenChatProvider(settings(), client).generate("问题", CONTEXTS)
    assert error.value.code == "LLM_CALL_FAILED"


def test_malformed_json_envelope_is_output_error():
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, text="bad json"))
    ) as client:
        with pytest.raises(DomainError) as error:
            QwenChatProvider(settings(), client).generate("问题", CONTEXTS)
    assert error.value.code == "LLM_OUTPUT_INVALID"


@pytest.mark.parametrize(
    "contexts",
    [
        [{"text": "缺少编号"}],
        [{"citation_id": True, "text": "错误编号"}],
        [{"citation_id": 1, "text": "   "}],
        CONTEXTS * 2,
    ],
)
def test_invalid_internal_context_is_rejected_before_network(contexts):
    requests = []
    with httpx.Client(transport=httpx.MockTransport(lambda request: requests.append(request))) as client:
        with pytest.raises(DomainError) as error:
            QwenChatProvider(settings(), client).generate("问题", contexts)
    assert error.value.code == "INVALID_CONTEXT"
    assert not requests
