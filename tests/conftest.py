"""默认测试与真实 MySQL、Milvus、模型凭据完全隔离。"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.core.container import AppContainer
from app.main import create_app
from app.models.entities import Base
from fakes import FakeChat, FakeEmbedding, FakeRetriever, FakeWriter


@pytest.fixture
def runtime(tmp_path):
    settings = Settings(
        _env_file=None,
        upload_dir=tmp_path / "storage",
        chunk_length_unit="characters",
        chunk_size_chars=200,
        chunk_overlap_chars=20,
        qwen_embedding_model="test-embedding",
        qwen_embedding_dimensions=4,
        qwen_chat_model="test-chat",
        max_upload_mb=1,
        max_request_body_mb=2,
    )
    engine = create_engine(
        "sqlite+pysqlite:///" + str(tmp_path / "test.sqlite"),
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, record):
        connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    writer = FakeWriter()
    container = AppContainer(
        settings=settings,
        engine=engine,
        session_factory=sessionmaker(engine, expire_on_commit=False),
        embedding=FakeEmbedding(settings),
        chat=FakeChat(),
        writer=writer,
        retriever=FakeRetriever(writer),
    )
    try:
        yield container
    finally:
        container.close()


@pytest.fixture
def client(runtime):
    with TestClient(create_app(runtime.settings, runtime)) as test_client:
        yield test_client


@pytest.fixture
def kb_id(client):
    response = client.post("/api/v1/knowledge-bases", json={"name": "测试知识库"})
    assert response.status_code == 201, response.text
    return response.json()["id"]
