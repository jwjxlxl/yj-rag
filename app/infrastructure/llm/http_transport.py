"""模型适配器共用的同步 HTTP 传输，不记录凭据和请求正文。"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from app.core.exceptions import DomainError


def _http_failure(status: int) -> tuple[str, str]:
    """仅从 HTTP 状态生成固定提示，不解析或回显供应商响应正文。"""
    known = {
        400: ("invalid_request", "请求参数被拒绝，请核对模型名称、维度及接口协议"),
        401: ("authentication_failed", "认证失败，请核对 API Key 是否有效且属于当前服务"),
        403: ("permission_denied", "访问被拒绝，请检查账号、业务空间及模型调用权限"),
        404: ("endpoint_or_model_not_found", "接口或模型不存在，请核对完整 URL、模型名称及服务部署"),
        405: ("method_not_allowed", "接口不支持 POST，请核对模型 endpoint 路径"),
        413: ("payload_too_large", "请求内容过大，请减小文本块或批处理大小"),
        422: ("invalid_parameters", "参数校验失败，请核对模型支持的维度、输入格式及接口协议"),
        429: ("rate_limited", "调用受限，请检查额度、配额及并发限制后重试"),
    }
    if status in known:
        return known[status]
    if 300 <= status < 400:
        return "redirect_rejected", "接口返回重定向，未转发凭据，请配置最终模型 endpoint"
    if 500 <= status < 600:
        return "upstream_unavailable", "上游服务异常，请检查服务状态后重试"
    return "http_error", "上游拒绝请求，请检查模型服务配置"


class JsonHttpTransport:
    """有限重试只适用于读取型模型调用，所有等待均计入外部 deadline。"""

    def __init__(
        self,
        *,
        url: str,
        api_key: str,
        timeout: float,
        error_code: str,
        error_message: str,
        response_error_code: str | None = None,
        retries: int = 2,
        backoff_seconds: float = 0.5,
        client: httpx.Client | None = None,
    ) -> None:
        self.url = url
        self.timeout = timeout
        self.error_code = error_code
        self.error_message = error_message
        self.response_error_code = response_error_code or error_code
        self.retries = retries
        self.backoff_seconds = backoff_seconds
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.client = client or httpx.Client(follow_redirects=False)
        self._owns_client = client is None

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def _remaining_timeout(self, deadline: float | None) -> float:
        if deadline is None:
            return self.timeout
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise DomainError(
                "UPSTREAM_TIMEOUT", "模型调用已超过处理时限", 504, retryable=True,
                details={"failure_kind": "deadline_exceeded"},
            )
        return min(self.timeout, remaining)

    def _call_error(
        self, kind: str, hint: str, retryable: bool, response: httpx.Response | None
    ) -> DomainError:
        """错误详情只包含分类与状态码，不包含 URL、Key、headers 或异常字符串。"""
        details: dict[str, Any] = {"failure_kind": kind}
        status_text = ""
        if response is not None:
            details["upstream_status"] = response.status_code
            status_text = f"（上游 HTTP {response.status_code}）"
        return DomainError(
            "UPSTREAM_TIMEOUT" if kind == "timeout" else self.error_code,
            f"{self.error_message}{status_text}：{hint}",
            504 if kind == "timeout" else 502,
            retryable=retryable,
            details=details,
        )

    def _delay(self, attempt: int, response: httpx.Response | None) -> float:
        fallback = self.backoff_seconds * (2**attempt)
        if response is None:
            return fallback
        value = response.headers.get("Retry-After")
        if not value:
            return fallback
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                when = parsedate_to_datetime(value)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)
                return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
            except (ValueError, TypeError, OverflowError):
                return fallback

    def post_json(self, payload: dict[str, Any], *, deadline: float | None = None) -> dict:
        """仅重试限流、短暂服务故障及传输错误；不重试认证和参数错误。"""
        for attempt in range(self.retries + 1):
            response = None
            failure_kind = "transport_error"
            hint = "网络传输失败，请检查网络连接及模型服务状态"
            try:
                response = self.client.post(
                    self.url,
                    headers=self.headers,
                    json=payload,
                    timeout=self._remaining_timeout(deadline),
                    # 注入的 Client 也不能继承默认认证或跟随模型网关重定向。
                    auth=None,
                    follow_redirects=False,
                )
                if response.is_success:
                    self._remaining_timeout(deadline)
                    try:
                        body = response.json()
                    except (ValueError, UnicodeDecodeError):
                        raise DomainError(
                            self.response_error_code, "模型服务返回了无效 JSON 响应", 502
                        ) from None
                    if not isinstance(body, dict):
                        raise DomainError(self.response_error_code, "模型服务响应格式错误", 502)
                    return body
                retryable = response.status_code == 429 or response.status_code in {500, 502, 503, 504}
                failure_kind, hint = _http_failure(response.status_code)
            except httpx.TimeoutException:
                failure_kind = "timeout"
                hint = "模型服务请求超时，请检查服务响应及超时配置"
                retryable = True
            except httpx.ProxyError:
                failure_kind = "proxy_error"
                hint = "代理连接失败，请检查运行后端的终端或系统代理配置"
                retryable = True
            except httpx.ConnectError:
                failure_kind = "connection_error"
                hint = "无法连接模型服务，请检查网络、DNS、TLS 证书及服务地址"
                retryable = True
            except httpx.TransportError:
                retryable = True

            if not retryable or attempt == self.retries:
                raise self._call_error(failure_kind, hint, retryable, response) from None

            delay = self._delay(attempt, response)
            # 不违背供应商的 Retry-After；过长等待让调用方稍后重试。
            if delay > 30 or not (0 <= delay < float("inf")):
                raise self._call_error(failure_kind, hint, True, response) from None
            if deadline is not None and time.monotonic() + delay >= deadline:
                raise DomainError(
                    "UPSTREAM_TIMEOUT", "模型重试超出剩余处理时限", 504, retryable=True,
                    details={"failure_kind": "deadline_exceeded"},
                ) from None
            time.sleep(delay)

        raise AssertionError("unreachable")
