"""统一配置；构造对象不联网，运行时校验在应用启动前显式执行。"""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.exceptions import DomainError


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Local Knowledge RAG"
    local_owner_id: int = Field(default=1, gt=0)
    # file:// 页面的浏览器 Origin 为 "null"；仅开放本地演示所需来源。
    cors_allow_origins: list[str] = Field(
        default_factory=lambda: ["null", "http://127.0.0.1:5500", "http://localhost:5500"]
    )
    mysql_host: str = "127.0.0.1"
    mysql_port: int = Field(default=3306, gt=0, le=65535)
    mysql_database: str = "rag"
    mysql_user: str = ""
    mysql_password: SecretStr = SecretStr("")
    mysql_charset: str = "utf8mb4"
    mysql_connect_timeout: int = Field(default=5, gt=0)

    embedding_provider: Literal["qwen_online", "sentence_transformers"] = "qwen_online"
    qwen_embedding_url: str = ""
    qwen_embedding_api_key: SecretStr = SecretStr("")
    qwen_embedding_model: str = "text-embedding-v4"
    qwen_embedding_dimensions: int = Field(default=1024, gt=0)
    qwen_embedding_batch_size: int = Field(default=10, gt=0, le=10)
    qwen_embedding_timeout_seconds: float = Field(default=30, gt=0)
    embedding_revision: str = "v1"
    local_embedding_model: str = ""
    local_embedding_device: str = "cpu"
    local_embedding_dimensions: int = Field(default=1024, gt=0)
    local_embedding_query_prefix: str = ""
    local_embedding_document_prefix: str = ""
    local_embedding_normalize: bool = True
    model_max_retries: int = Field(default=2, ge=0, le=5)
    model_retry_backoff_seconds: float = Field(default=0.5, ge=0, le=5)

    qwen_chat_url: str = ""
    qwen_chat_api_key: SecretStr = SecretStr("")
    qwen_chat_model: str = "qwen-plus"
    qwen_chat_timeout_seconds: float = Field(default=60, gt=0)
    qwen_chat_temperature: float = Field(default=0.2, ge=0, le=2)
    qwen_chat_max_output_tokens: int = Field(default=1024, gt=0)

    milvus_uri: str = "http://localhost:19530"
    milvus_token: SecretStr = SecretStr("")
    milvus_db_name: str = "default"
    milvus_collection: str = "kb_chunks_qwen_v4_1024_v1"
    milvus_consistency_level: Literal["Strong"] = "Strong"
    milvus_timeout_seconds: float = Field(default=15, gt=0)
    milvus_insert_batch_size: int = Field(default=100, gt=0, le=1000)
    milvus_text_max_bytes: int = Field(default=32768, gt=0, le=65535)
    dense_top_k: int = Field(default=50, ge=20, le=1000)
    bm25_top_k: int = Field(default=50, ge=20, le=1000)
    fusion_top_k: int = Field(default=20, ge=20, le=1000)
    rrf_k: int = Field(default=60, ge=1, le=16384)
    hnsw_ef: int = Field(default=128, ge=20)

    upload_dir: Path = Path("storage")
    max_upload_mb: int = Field(default=20, gt=0)
    max_request_body_mb: int = Field(default=22, gt=0)
    max_document_pages: int = Field(default=100, gt=0)
    max_chunks_per_upload: int = Field(default=1000, gt=0)
    max_docx_uncompressed_mb: int = Field(default=100, gt=0)
    max_docx_members: int = Field(default=10000, gt=0)
    upload_timeout_seconds: float = Field(default=180, gt=0)
    chunk_length_unit: Literal["tokens", "characters"] = "tokens"
    tokenizer_path: Path | None = None
    chunk_target_tokens: int = Field(default=600, gt=0)
    chunk_overlap_tokens: int = Field(default=90, ge=0)
    chunk_size_chars: int = Field(default=1800, gt=0)
    chunk_overlap_chars: int = Field(default=270, ge=0)
    max_question_chars: int = Field(default=4000, gt=0, le=4000)
    max_context_chunks: int = Field(default=20, ge=1, le=20)
    context_top_k: int = Field(default=8, gt=0, le=20)
    context_max_tokens: int = Field(default=6000, gt=0)
    request_timeout_seconds: float = Field(default=120, gt=0)
    max_scope_versions: int = Field(default=5000, gt=0)

    @model_validator(mode="after")
    def validate_limits(self):
        if "*" in self.cors_allow_origins:
            raise ValueError("CORS_ALLOW_ORIGINS 必须填写明确来源，不能使用 *")
        if self.chunk_overlap_tokens >= self.chunk_target_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS 必须小于 CHUNK_TARGET_TOKENS")
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("CHUNK_OVERLAP_CHARS 必须小于 CHUNK_SIZE_CHARS")
        if self.max_request_body_mb <= self.max_upload_mb:
            raise ValueError("MAX_REQUEST_BODY_MB 必须大于 MAX_UPLOAD_MB")
        if self.context_top_k > self.max_context_chunks:
            raise ValueError("CONTEXT_TOP_K 不能大于 MAX_CONTEXT_CHUNKS")
        return self

    def validate_runtime(self) -> None:
        """只报告字段名称，不在错误中泄露配置值。"""
        missing = []
        if not self.mysql_user:
            missing.append("MYSQL_USER")
        if self.embedding_provider == "qwen_online":
            if not self.qwen_embedding_url:
                missing.append("QWEN_EMBEDDING_URL")
            if not self.qwen_embedding_api_key.get_secret_value():
                missing.append("QWEN_EMBEDDING_API_KEY")
        elif not self.local_embedding_model:
            missing.append("LOCAL_EMBEDDING_MODEL")
        if not self.qwen_chat_url:
            missing.append("QWEN_CHAT_URL")
        if not self.qwen_chat_api_key.get_secret_value():
            missing.append("QWEN_CHAT_API_KEY")
        if self.chunk_length_unit == "tokens" and (
            self.tokenizer_path is None or not self.tokenizer_path.is_file()
        ):
            missing.append("TOKENIZER_PATH")
        if missing:
            raise DomainError("CONFIGURATION_ERROR", "缺少或无效配置: " + ", ".join(missing), 503)
        from urllib.parse import urlsplit

        for key, url, suffix in (
            ("QWEN_EMBEDDING_URL", self.qwen_embedding_url, "/embeddings"),
            ("QWEN_CHAT_URL", self.qwen_chat_url, "/chat/completions"),
        ):
            if key == "QWEN_EMBEDDING_URL" and self.embedding_provider != "qwen_online":
                continue
            endpoint_error = DomainError(
                "CONFIGURATION_ERROR",
                f"{key} 必须为完整 HTTP(S) endpoint，路径应以 {suffix} 结尾；"
                "请补全接口路径，不要只填写 base_url（例如 /api/v1 或 /compatible-mode/v1）",
                503,
            )
            try:
                parsed = urlsplit(url)
            except ValueError:
                # 畸形 URL 也只报告固定提示，避免解析器异常暴露配置内容。
                raise endpoint_error from None
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.netloc
                or not parsed.path.rstrip("/").endswith(suffix)
            ):
                raise endpoint_error
