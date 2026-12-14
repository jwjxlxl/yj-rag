"""显式启用的小额在线契约测试，只发送固定测试文本，不读取应用 .env。"""

import os

import pytest

from app.core.config import Settings
from app.infrastructure.embeddings.qwen_online import QwenOnlineEmbedding
from app.infrastructure.llm.qwen_chat import QwenChatProvider

pytestmark = [
    pytest.mark.contract,
    pytest.mark.skipif(
        os.environ.get("RUN_QWEN_CONTRACT") != "1",
        reason="需要显式启用 RUN_QWEN_CONTRACT=1；会产生在线模型调用费用",
    ),
]


def test_online_embedding_and_grounded_answer():
    required = (
        "TEST_QWEN_EMBEDDING_URL",
        "TEST_QWEN_EMBEDDING_API_KEY",
        "TEST_QWEN_CHAT_URL",
        "TEST_QWEN_CHAT_API_KEY",
    )
    if any(not os.environ.get(key) for key in required):
        pytest.fail("在线契约测试需要独立 TEST_QWEN_* 配置")
    settings = Settings(
        _env_file=None,
        chunk_length_unit="characters",
        model_max_retries=0,
        qwen_embedding_url=os.environ["TEST_QWEN_EMBEDDING_URL"],
        qwen_embedding_api_key=os.environ["TEST_QWEN_EMBEDDING_API_KEY"],
        qwen_embedding_model=os.environ.get("TEST_QWEN_EMBEDDING_MODEL", "text-embedding-v4"),
        qwen_embedding_dimensions=int(os.environ.get("TEST_QWEN_EMBEDDING_DIMENSIONS", "1024")),
        qwen_chat_url=os.environ["TEST_QWEN_CHAT_URL"],
        qwen_chat_api_key=os.environ["TEST_QWEN_CHAT_API_KEY"],
        qwen_chat_model=os.environ.get("TEST_QWEN_CHAT_MODEL", "qwen-plus"),
        qwen_chat_max_output_tokens=256,
    )
    embedding = QwenOnlineEmbedding(settings)
    chat = QwenChatProvider(settings)
    try:
        vectors = embedding.embed_documents(["项目代号是青松。", "项目代号是什么？"])
        assert len(vectors) == 2
        assert all(len(vector) == settings.qwen_embedding_dimensions for vector in vectors)
        result = chat.generate("项目代号是什么？", [{"citation_id": 1, "text": "项目代号是青松。"}])
        assert not result.insufficient_evidence
        assert result.citation_ids == [1]
        assert "青松" in result.answer
    finally:
        embedding.close()
        chat.close()
