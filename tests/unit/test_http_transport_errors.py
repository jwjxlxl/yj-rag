"""上游错误分类必须可操作，同时不能泄露凭据、请求或供应商原文。"""

import json
import time
import traceback

import httpx
import pytest

from app.core.exceptions import DomainError
from app.infrastructure.llm.http_transport import JsonHttpTransport


def transport(client, *, error_code="EMBEDDING_CALL_FAILED", retries=2):
    return JsonHttpTransport(
        url="https://private-endpoint.example/v1/embeddings?token=private-query-secret",
        api_key="private-api-key",
        timeout=5,
        error_code=error_code,
        error_message="模型调用失败",
        retries=retries,
        backoff_seconds=0,
        client=client,
    )


def assert_safe(error):
    visible = str(error) + json.dumps(error.details) + "".join(traceback.format_exception(error))
    for secret in (
        "private-endpoint", "private-query-secret", "private-api-key", "private-document",
        "private-provider-body", "private-header", "private-exception-detail",
    ):
        assert secret not in visible


@pytest.mark.parametrize(
    "status,kind,hint,calls_expected",
    [
        (400, "invalid_request", "请求参数", 1),
        (401, "authentication_failed", "认证失败", 1),
        (403, "permission_denied", "调用权限", 1),
        (404, "endpoint_or_model_not_found", "接口或模型不存在", 1),
        (405, "method_not_allowed", "POST", 1),
        (413, "payload_too_large", "内容过大", 1),
        (422, "invalid_parameters", "参数校验", 1),
        (429, "rate_limited", "配额", 3),
        (500, "upstream_unavailable", "上游服务异常", 3),
        (502, "upstream_unavailable", "上游服务异常", 3),
        (503, "upstream_unavailable", "上游服务异常", 3),
        (504, "upstream_unavailable", "上游服务异常", 3),
        (501, "upstream_unavailable", "上游服务异常", 1),
        (307, "redirect_rejected", "重定向", 1),
        (418, "http_error", "上游拒绝", 1),
    ],
)
def test_http_status_has_safe_actionable_message_and_preserves_retry_policy(status, kind, hint, calls_expected):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            status,
            json={"error": {"message": "private-provider-body private-api-key private-document"}},
            headers={"X-Request-Id": "private-header", "Location": "https://private-endpoint.example"},
        )

    payload = {"input": "private-document"}
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(DomainError) as caught:
            transport(client).post_json(payload)
    error = caught.value
    assert error.code == "EMBEDDING_CALL_FAILED"
    assert error.status_code == 502
    assert error.retryable is (calls_expected == 3)
    assert len(calls) == calls_expected
    assert hint in error.message
    assert f"HTTP {status}" in error.message
    assert error.details == {"failure_kind": kind, "upstream_status": status}
    assert_safe(error)


@pytest.mark.parametrize(
    "exception,kind,hint,code,status",
    [
        (httpx.ProxyError, "proxy_error", "代理连接失败", "EMBEDDING_CALL_FAILED", 502),
        (httpx.ConnectError, "connection_error", "无法连接模型服务", "EMBEDDING_CALL_FAILED", 502),
        (httpx.ReadError, "transport_error", "网络传输失败", "EMBEDDING_CALL_FAILED", 502),
        (httpx.ReadTimeout, "timeout", "超时", "UPSTREAM_TIMEOUT", 504),
    ],
)
def test_transport_failures_are_classified_without_exception_details(exception, kind, hint, code, status):
    calls = []

    def handler(request):
        calls.append(request)
        raise exception("private-exception-detail private-api-key", request=request)

    payload = {"input": "private-document"}
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(DomainError) as caught:
            transport(client).post_json(payload)
    error = caught.value
    assert error.code == code
    assert error.status_code == status
    assert error.retryable is True
    assert len(calls) == 3
    assert hint in error.message
    assert error.details == {"failure_kind": kind}
    assert_safe(error)


def test_retry_after_too_long_preserves_upstream_status_without_sleeping(monkeypatch):
    monkeypatch.setattr("app.infrastructure.llm.http_transport.time.sleep", lambda _: pytest.fail("slept"))
    with httpx.Client(transport=httpx.MockTransport(
        lambda _: httpx.Response(429, headers={"Retry-After": "999"})
    )) as client:
        with pytest.raises(DomainError) as caught:
            transport(client).post_json({})
    assert caught.value.details == {"failure_kind": "rate_limited", "upstream_status": 429}
    assert caught.value.code == "EMBEDDING_CALL_FAILED"


def test_exhausted_deadline_is_distinct_from_http_gateway_timeout():
    with httpx.Client(transport=httpx.MockTransport(lambda _: pytest.fail("made request"))) as client:
        with pytest.raises(DomainError) as caught:
            transport(client).post_json({}, deadline=time.monotonic() - 1)
    assert caught.value.code == "UPSTREAM_TIMEOUT"
    assert caught.value.details == {"failure_kind": "deadline_exceeded"}


def test_chat_transport_keeps_its_own_error_code():
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(401))) as client:
        with pytest.raises(DomainError) as caught:
            transport(client, error_code="LLM_CALL_FAILED").post_json({})
    assert caught.value.code == "LLM_CALL_FAILED"
    assert caught.value.details == {"failure_kind": "authentication_failed", "upstream_status": 401}
