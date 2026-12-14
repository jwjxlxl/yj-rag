import traceback
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import DomainError


def settings(**kwargs):
    values = dict(
        _env_file=None,
        mysql_user="rag",
        chunk_length_unit="characters",
        qwen_embedding_url="https://example.invalid/v1/embeddings",
        qwen_embedding_api_key="fake-key",
        qwen_chat_url="https://example.invalid/v1/chat/completions",
        qwen_chat_api_key="fake-chat-key",
    )
    return Settings(**(values | kwargs))


def test_runtime_configuration_accepts_explicit_character_mode():
    settings().validate_runtime()


def test_secret_does_not_appear_in_configuration_errors():
    with pytest.raises(DomainError) as error:
        settings(qwen_embedding_url="https://invalid/v1").validate_runtime()
    assert "fake-key" not in str(error.value)
    assert "QWEN_EMBEDDING_URL" in str(error.value)


@pytest.mark.parametrize(
    "field,suffix",
    [
        ("qwen_embedding_url", "/embeddings"),
        ("qwen_chat_url", "/chat/completions"),
    ],
)
def test_runtime_configuration_accepts_full_api_endpoint(field, suffix):
    settings(**{field: "https://example.invalid/api/v1" + suffix}).validate_runtime()


@pytest.mark.parametrize(
    "field,suffix",
    [
        ("qwen_embedding_url", "/embeddings"),
        ("qwen_chat_url", "/chat/completions"),
    ],
)
def test_base_url_error_explains_endpoint_without_exposing_credentials(field, suffix):
    base_url = "https://fake-url-user:fake-url-password@example.invalid/api/v1?token=fake-query-token"
    with pytest.raises(DomainError) as error:
        settings(**{field: base_url}).validate_runtime()

    assert error.value.code == "CONFIGURATION_ERROR"
    message = str(error.value)
    assert field.upper() in message
    assert suffix in message
    for secret in ("fake-url-user", "fake-url-password", "fake-query-token"):
        assert secret not in message


@pytest.mark.parametrize("field", ["qwen_embedding_url", "qwen_chat_url"])
def test_malformed_endpoint_has_safe_error_without_parser_traceback(field):
    malformed_url = "https://[fake-url-secret/api/v1"
    with pytest.raises(DomainError) as error:
        settings(**{field: malformed_url}).validate_runtime()

    assert error.value.code == "CONFIGURATION_ERROR"
    assert field.upper() in str(error.value)
    assert error.value.__suppress_context__ is True
    displayed_traceback = "".join(traceback.format_exception(error.value))
    assert "ValueError" not in displayed_traceback
    assert "fake-url-secret" not in displayed_traceback


def test_token_mode_requires_actual_tokenizer_file():
    with pytest.raises(DomainError, match="TOKENIZER_PATH"):
        settings(chunk_length_unit="tokens", tokenizer_path=Path("missing-tokenizer.json")).validate_runtime()


@pytest.mark.parametrize(
    "overrides",
    [
        {"chunk_target_tokens": 5, "chunk_overlap_tokens": 5},
        {"chunk_size_chars": 10, "chunk_overlap_chars": 11},
        {"max_request_body_mb": 20, "max_upload_mb": 20},
        {"context_top_k": 9, "max_context_chunks": 8},
    ],
)
def test_invalid_resource_limits_fail_early(overrides):
    with pytest.raises(ValidationError):
        settings(**overrides)
