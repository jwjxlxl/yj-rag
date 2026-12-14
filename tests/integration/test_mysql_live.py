"""显式 opt-in 的真实 MySQL 迁移和 repository 事务测试。

仅 RUN_MYSQL_INTEGRATION=1 时启用，连接只读取 TEST_MYSQL_HOST、
TEST_MYSQL_PORT（默认 3306）、TEST_MYSQL_USER、TEST_MYSQL_PASSWORD。
不读取应用 .env，不接受现有数据库名；每次只新建 rag_it_<uuid> 隔离库。

测试账号需要 CREATE DATABASE、DROP DATABASE 及新库中的 DDL/DML 权限。
测试通过真实 Alembic 升级创建 schema，结束时只删除成功创建的随机测试库。
这是 MySQL 契约测试，不连接 Milvus，也不调用任何模型服务。
"""

import os
import re
import uuid
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import URL, create_engine, func, inspect, select, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

from app.core.exceptions import DomainError
from app.models.domain import EmbeddingProfile, SourceLocation, TextChunk
from app.models.entities import Base, ChunkOccurrence, Document, IngestionRequest
from app.repositories.document_repository import DocumentRepository
from app.services.deduplication_service import deduplicate

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_MYSQL_INTEGRATION") != "1",
        reason="需要显式设置 RUN_MYSQL_INTEGRATION=1",
    ),
]

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def isolated_mysql_repository():
    required = ("TEST_MYSQL_HOST", "TEST_MYSQL_USER", "TEST_MYSQL_PASSWORD")
    missing = [key for key in required if key not in os.environ]
    if missing:
        pytest.fail("真实 MySQL 测试缺少明确配置: " + ", ".join(missing))
    if not os.environ["TEST_MYSQL_HOST"] or not os.environ["TEST_MYSQL_USER"]:
        pytest.fail("TEST_MYSQL_HOST 和 TEST_MYSQL_USER 不能为空")
    try:
        port = int(os.environ.get("TEST_MYSQL_PORT", "3306"))
    except ValueError:
        pytest.fail("TEST_MYSQL_PORT 必须为有效整数")
    if not 1 <= port <= 65535:
        pytest.fail("TEST_MYSQL_PORT 不在有效端口范围内")

    # 标识符只来自本测试生成的 UUID，不允许配置替换为用户数据库名。
    database = "rag_it_" + uuid.uuid4().hex
    assert re.fullmatch(r"rag_it_[0-9a-f]{32}", database)
    url = URL.create(
        "mysql+pymysql",
        host=os.environ["TEST_MYSQL_HOST"],
        port=port,
        username=os.environ["TEST_MYSQL_USER"],
        password=os.environ["TEST_MYSQL_PASSWORD"],
        query={"charset": "utf8mb4"},
    )
    engine_options = {
        "poolclass": NullPool,
        "hide_parameters": True,
        "connect_args": {"connect_timeout": 5, "read_timeout": 15, "write_timeout": 15},
    }
    admin_engine = create_engine(url, **engine_options)
    test_engine = None
    created = False
    try:
        with admin_engine.connect().execution_options(isolation_level="AUTOCOMMIT") as admin:
            admin.execute(
                text(f"CREATE DATABASE `{database}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
            )
            created = True
        test_engine = create_engine(url.set(database=database), **engine_options)
        config = Config(str(ROOT / "alembic.ini"))
        with test_engine.begin() as connection:
            # env.py 使用这个已配置连接，不实例化读取 .env 的 Settings。
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
            assert set(Base.metadata.tables).issubset(inspect(connection).get_table_names())
        factory = sessionmaker(test_engine, expire_on_commit=False)
        yield DocumentRepository(factory), factory
    finally:
        if test_engine is not None:
            test_engine.dispose()
        try:
            if created:
                # 创建失败时不能删除可能已存在的库；不使用 DROP ... IF EXISTS 掩盖错误。
                assert re.fullmatch(r"rag_it_[0-9a-f]{32}", database)
                with admin_engine.connect().execution_options(isolation_level="AUTOCOMMIT") as admin:
                    admin.execute(text(f"DROP DATABASE `{database}`"))
        finally:
            admin_engine.dispose()


def test_live_mysql_migration_idempotency_publication_and_retry(isolated_mysql_repository, tmp_path):
    repo, sessions = isolated_mysql_repository
    kb_id = int(repo.create_kb("隔离测试知识库", 1)["id"])
    profile = EmbeddingProfile("integration", "deterministic-vectors", 3)
    arguments = {
        "kb_id": kb_id,
        "owner_id": 1,
        "file_name": "sample.txt",
        "file_hash": "a" * 64,
        "pipeline": "b" * 64,
        "profile": profile,
        "collection_name": "integration_metadata_only",
    }
    first = repo.reserve(**arguments, idempotency_key="Upload-A")
    assert not first.reused
    assert repo.publication_state(first.version_id) == "unpublished"

    with pytest.raises(DomainError) as busy:
        repo.reserve(**arguments, idempotency_key="upload-a")
    assert busy.value.code == "DOCUMENT_PROCESSING"
    # 测试库默认不区分大小写；幂等键列必须采用迁移中的二进制排序规则。
    with sessions() as session:
        assert session.scalar(select(func.count()).select_from(IngestionRequest)) == 2

    with pytest.raises(DomainError) as conflict:
        repo.reserve(**{**arguments, "file_hash": "c" * 64}, idempotency_key="Upload-A")
    assert conflict.value.code == "IDEMPOTENCY_CONFLICT"

    source = tmp_path / "source.txt"
    source.write_text("报销需提交发票。\n\n报销需提交发票。", encoding="utf-8")
    repo.stage(first.version_id, "indexing", source)
    chunks = [
        TextChunk(
            index=index,
            text="报销需提交发票。",
            embedding_text="报销需提交发票。",
            content_hash="",
            locations=[SourceLocation(source_start=index * 10, source_end=index * 10 + 8)],
            unit_count=8,
        )
        for index in range(2)
    ]
    unique = deduplicate(chunks, first.version_id)
    assert len(unique) == 1
    # 使用确定性模拟主键，只验证 MySQL 事务；没有执行真实 Milvus 写入。
    repo.save_chunks(first.version_id, unique, [900000000000000001], raw_count=2)
    repo.publish(first.version_id)
    assert repo.publication_state(first.version_id) == "published"
    assert repo.fail(first.version_id, "MUST_NOT_UNPUBLISH") is False
    assert repo.reserve(**arguments, idempotency_key="Upload-A").reused
    assert repo.reserve(**arguments, idempotency_key="another-key").reused
    assert repo.list_documents(kb_id, 1, key="upload-a")["request_status"] == "completed"
    detail = repo.detail(kb_id, 1, first.document_id)
    assert detail["status"] == "ready"
    assert detail["raw_chunk_count"] == 2 and detail["unique_chunk_count"] == 1
    with sessions() as session:
        assert session.scalar(select(func.count()).select_from(ChunkOccurrence)) == 2

    # 失败重试版本独立；旧尝试迟到的补偿不能取消新尝试。
    retry_arguments = {**arguments, "file_hash": "d" * 64}
    old = repo.reserve(**retry_arguments, idempotency_key="retry-old")
    assert repo.fail(old.version_id, "SIMULATED_FAILURE")
    current = repo.reserve(**retry_arguments, idempotency_key="retry-current")
    assert current.version_id != old.version_id
    assert repo.fail(old.version_id, "LATE_OLD_FAILURE")
    repo.stage(current.version_id, "embedding")
    with sessions() as session:
        assert session.get(Document, current.document_id).status == "processing"
    with pytest.raises(DomainError) as delete_busy:
        repo.begin_delete(kb_id, 1, current.document_id)
    assert delete_busy.value.code == "DOCUMENT_PROCESSING"

    # 这里只测试删除的元数据事务，不将它当作 Milvus/文件清理验收。
    assert repo.begin_delete(kb_id, 1, first.document_id)
    assert repo.active_versions(kb_id, 1) == []
    repo.finish_delete(kb_id, 1, first.document_id)
    assert repo.detail(kb_id, 1, first.document_id)["status"] == "deleted"
