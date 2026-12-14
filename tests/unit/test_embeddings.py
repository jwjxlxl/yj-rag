"""模型适配契约测试：只使用 HTTP mock 和本地模型替身。"""

import json
import sys
import time
from types import SimpleNamespace

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import DomainError
from app.infrastructure.embeddings.factory import create_embedding_provider
from app.infrastructure.embeddings.qwen_online import QwenOnlineEmbedding
from app.infrastructure.embeddings.sentence_transformer_local import SentenceTransformerEmbedding


def settings(**overrides):
    return Settings(
        _env_file=None,
        qwen_embedding_url="https://models.example/v1/embeddings",
        qwen_embedding_api_key="test-key",
        qwen_embedding_dimensions=3,
        model_retry_backoff_seconds=0,
        **overrides,
    )


def client_for(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def valid_body(count=1):
    return {"data": [{"index": i, "embedding": [float(i + 1), 2.0, 3.0]} for i in range(count)]}


def test_batches_and_reorders_response_by_index():
    batches = []

    def handler(request):
        assert request.url.path == "/v1/embeddings"
        assert request.headers["Authorization"] == "Bearer test-key"
        payload = json.loads(request.content)
        assert payload["dimensions"] == 3
        assert payload["encoding_format"] == "float"
        batches.append(payload["input"])
        rows = [
            {"index": index, "embedding": [float(text), 1.0, 2.0]}
            for index, text in enumerate(payload["input"])
        ]
        return httpx.Response(200, json={"data": list(reversed(rows))})

    with client_for(handler) as client:
        provider = QwenOnlineEmbedding(settings(), client)
        result = provider.embed_documents([str(i) for i in range(23)])
    assert list(map(len, batches)) == [10, 10, 3]
    assert [vector[0] for vector in result] == list(range(23))


@pytest.mark.parametrize(
    "body",
    [
        {"data": []},
        {"data": [{"index": 1, "embedding": [1, 2, 3]}]},
        {"data": [{"index": True, "embedding": [1, 2, 3]}]},
        {"data": [{"embedding": [1, 2, 3]}]},
        {"data": [{"index": 0, "embedding": [1, 2]}]},
        {"data": [{"index": 0, "embedding": [1, 2, float("nan")]}]},
        {"data": [{"index": 0, "embedding": [1, 2, float("inf")]}]},
        {"data": [{"index": 0, "embedding": [1, 2, 1e100]}]},
        {"data": [{"index": 0, "embedding": [1, True, 2]}]},
        {"data": [{"index": 0, "embedding": [0, 0, 0]}]},
        {"data": [{"index": 0, "embedding": ["1", 2, 3]}]},
    ],
)
def test_rejects_invalid_embeddings(body):
    with client_for(lambda _: httpx.Response(200, content=json.dumps(body))) as client:
        with pytest.raises(DomainError) as error:
            QwenOnlineEmbedding(settings(), client).embed_query("问题")
    assert error.value.code == "EMBEDDING_RESPONSE_INVALID"


def test_duplicate_response_indices_are_rejected():
    body = {"data": [{"index": 0, "embedding": [1, 2, 3]}] * 2}
    with client_for(lambda _: httpx.Response(200, json=body)) as client:
        with pytest.raises(DomainError, match="索引"):
            QwenOnlineEmbedding(settings(), client).embed_documents(["a", "b"])


@pytest.mark.parametrize("content", ["not json", "[]", "null"])
def test_invalid_json_envelope_is_response_error(content):
    with client_for(lambda _: httpx.Response(200, content=content)) as client:
        with pytest.raises(DomainError) as error:
            QwenOnlineEmbedding(settings(), client).embed_query("问题")
    assert error.value.code == "EMBEDDING_RESPONSE_INVALID"


def test_retries_429_but_keeps_same_model():
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json=valid_body())

    with client_for(handler) as client:
        result = create_embedding_provider(settings(), client).embed_query("问题")
    assert result == [1.0, 2.0, 3.0]
    assert len(calls) == 2
    assert calls[0] == calls[1]


def test_authentication_error_is_not_retried_or_exposed():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(401, text="private-provider-detail")

    with client_for(handler) as client:
        with pytest.raises(DomainError) as error:
            QwenOnlineEmbedding(settings(), client).embed_query("问题")
    assert len(calls) == 1
    assert error.value.code == "EMBEDDING_CALL_FAILED"
    assert error.value.retryable is False
    assert "private-provider-detail" not in str(error.value)


def test_injected_client_auth_and_redirects_cannot_override_provider_auth():
    calls = []

    def handler(request):
        calls.append(request)
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(307, headers={"Location": "https://other.example/steal"})

    with httpx.Client(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
        auth=("default-user", "default-password"),
    ) as client:
        with pytest.raises(DomainError):
            QwenOnlineEmbedding(settings(), client).embed_query("private-material")
    assert len(calls) == 1


def test_timeouts_have_finite_retry_count():
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ReadTimeout("timeout", request=request)

    with client_for(handler) as client:
        with pytest.raises(DomainError) as error:
            QwenOnlineEmbedding(settings(model_max_retries=2), client).embed_query("问题")
    assert len(calls) == 3
    assert error.value.code == "UPSTREAM_TIMEOUT"
    assert error.value.status_code == 504


def test_expired_deadline_sends_no_request():
    calls = []
    with client_for(lambda request: calls.append(request)) as client:
        with pytest.raises(DomainError) as error:
            QwenOnlineEmbedding(settings(), client).embed_query("问题", deadline=time.monotonic() - 1)
    assert not calls
    assert error.value.code == "UPSTREAM_TIMEOUT"


def test_retry_after_cannot_exceed_remaining_deadline():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "10"})

    with client_for(handler) as client:
        with pytest.raises(DomainError) as error:
            QwenOnlineEmbedding(settings(), client).embed_query("问题", deadline=time.monotonic() + 1)
    assert len(calls) == 1
    assert error.value.code == "UPSTREAM_TIMEOUT"


def test_empty_batch_does_not_call_api_and_borrowed_client_remains_open():
    calls = []
    with client_for(lambda request: calls.append(request)) as client:
        provider = QwenOnlineEmbedding(settings(), client)
        assert provider.embed_documents([]) == []
        provider.close()
        assert not client.is_closed
        with pytest.raises(DomainError):
            provider.embed_documents([" "])
    assert not calls


def test_online_factory_does_not_import_local_runtime(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with client_for(lambda _: httpx.Response(200, json=valid_body())) as client:
        assert create_embedding_provider(settings(), client).embed_query("问题") == [1, 2, 3]


class FakeLocalModel:
    max_seq_length = 50

    def __init__(self, model, device):
        self.calls = []

    def get_sentence_embedding_dimension(self):
        return 3

    def tokenizer(self, inputs, **kwargs):
        assert kwargs == {"truncation": False, "add_special_tokens": True}
        return {"input_ids": [[1] * (len(text) + 2) for text in inputs]}

    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        return [[float(len(text)), 1, 2] for text in texts]


def local_settings(**overrides):
    return settings(
        embedding_provider="sentence_transformers",
        local_embedding_model="local-model",
        local_embedding_dimensions=3,
        local_embedding_document_prefix="doc:",
        local_embedding_query_prefix="query:",
        **overrides,
    )


def test_local_adapter_applies_explicit_query_and_document_profiles(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeLocalModel)
    )
    provider = SentenceTransformerEmbedding(local_settings())
    provider.embed_documents(["资料"])
    provider.embed_query("问题")
    assert provider.model.calls[0][0] == ["doc:资料"]
    assert provider.model.calls[1][0] == ["query:问题"]
    assert provider.model.calls[0][1]["normalize_embeddings"] is True
    with client_for(lambda _: httpx.Response(200, json=valid_body())) as client:
        assert provider.profile.fingerprint != QwenOnlineEmbedding(settings(), client).profile.fingerprint


def test_local_adapter_rejects_silent_truncation(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeLocalModel)
    )
    provider = SentenceTransformerEmbedding(local_settings())
    with pytest.raises(DomainError) as error:
        provider.embed_query("过长" * 40)
    assert error.value.code == "EMBEDDING_INPUT_TOO_LONG"
    assert not provider.model.calls


def test_local_adapter_checks_deadline_between_batches(monkeypatch):
    import app.infrastructure.embeddings.sentence_transformer_local as local_module

    clock = [0.0]

    class SlowLocalModel(FakeLocalModel):
        def encode(self, texts, **kwargs):
            result = super().encode(texts, **kwargs)
            clock[0] += 11
            return result

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=SlowLocalModel)
    )
    monkeypatch.setattr(local_module.time, "monotonic", lambda: clock[0])
    config = local_settings().model_copy(update={"qwen_embedding_batch_size": 2})
    provider = SentenceTransformerEmbedding(config)
    with pytest.raises(DomainError) as error:
        provider.embed_documents(["a", "b", "c", "d"], deadline=10)
    assert error.value.code == "UPSTREAM_TIMEOUT"
    assert len(provider.model.calls) == 1


def test_local_optional_dependency_missing_is_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(DomainError) as error:
        SentenceTransformerEmbedding(local_settings())
    assert error.value.code == "CONFIGURATION_ERROR"


def test_local_dimensions_must_match_collection_contract(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeLocalModel)
    )
    config = local_settings().model_copy(update={"local_embedding_dimensions": 4})
    with pytest.raises(DomainError, match="维度"):
        SentenceTransformerEmbedding(config)
