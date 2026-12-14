"""显式 opt-in 的真实 Milvus 契约测试，只创建随机命名的测试 collection。

RUN_MILVUS_INTEGRATION=1 且 TEST_MILVUS_URI 配置后才会连接服务。
可选 TEST_MILVUS_TOKEN、TEST_MILVUS_DB_NAME；不读取应用 .env。
"""

import os
import uuid

import pytest
from pymilvus import MilvusClient

from app.core.config import Settings
from app.core.exceptions import DomainError
from app.infrastructure.milvus.collection_manager import CollectionManager
from app.infrastructure.milvus.client_factory import grpc_options
from app.infrastructure.milvus.vector_retriever import VectorRetriever, build_scope_filter
from app.infrastructure.milvus.vector_writer import VectorWriter
from app.models.domain import EmbeddingProfile, SearchScope


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_MILVUS_INTEGRATION") != "1",
        reason="需要显式设置 RUN_MILVUS_INTEGRATION=1",
    ),
]


def test_live_auto_id_bm25_hybrid_filter_and_delete():
    uri = os.environ.get("TEST_MILVUS_URI")
    if not uri:
        pytest.fail("真实集成测试必须明确配置 TEST_MILVUS_URI")
    collection = "rag_it_" + uuid.uuid4().hex
    settings = Settings(
        _env_file=None,
        milvus_uri=uri,
        milvus_token=os.environ.get("TEST_MILVUS_TOKEN", ""),
        milvus_db_name=os.environ.get("TEST_MILVUS_DB_NAME", "default"),
        milvus_collection=collection,
        qwen_embedding_dimensions=3,
        embedding_provider="qwen_online",
        chunk_length_unit="characters",
        milvus_timeout_seconds=60,
    )
    client = MilvusClient(
        uri=uri,
        token=settings.milvus_token.get_secret_value(),
        db_name=settings.milvus_db_name,
        timeout=60,
        grpc_options=grpc_options(settings),
    )
    profile = EmbeddingProfile("integration", "deterministic-vectors", 3)
    manager = CollectionManager(client, settings)
    writer = VectorWriter(client, settings)
    retriever = VectorRetriever(client, settings)

    def record(key, text, vector, kb_id=1, version_id=201, index=0):
        return {
            "kb_id": kb_id,
            "document_id": kb_id * 100 + 1,
            "document_version_id": version_id,
            "chunk_index": index,
            "chunk_key": key,
            "text": text,
            "dense_vector": vector,
            "file_name": "fixture.txt",
            "heading": "测试资料",
            "page_start": 0,
            "page_end": 0,
            "source_start": 0,
            "source_end": len(text),
        }

    try:
        manager.ensure_collection(profile)
        manager.ensure_collection(profile)
        assert manager.is_ready()
        with pytest.raises(DomainError, match="Embedding profile"):
            manager.ensure_collection(EmbeddingProfile("integration", "another-model", 3))

        rows = [
            record("invoice", "员工报销需要发票和审批单。", [1.0, 0.0, 0.0]),
            record("travel", "出差可以乘坐高铁二等座。", [0.0, 1.0, 0.0], index=1),
        ]
        ids = writer.insert_chunks(201, rows)
        assert len(ids) == 2 and len(set(ids)) == 2
        assert all(isinstance(value, int) and value > 0 for value in ids)
        writer.verify_version(201, 2)
        writer.insert_chunks(
            202,
            [
                record(
                    "private",
                    "员工报销需要发票和审批单。",
                    [1.0, 0.0, 0.0],
                    kb_id=2,
                    version_id=202,
                )
            ],
        )
        writer.verify_version(202, 1)

        scope = SearchScope(1, [201])
        # 直接查询稀疏字段证明是 Milvus 原生 BM25 实际生成并可检索。
        sparse = client.search(
            collection_name=collection,
            data=["报销发票审批单"],
            anns_field="sparse_vector",
            search_params={"metric_type": "BM25", "params": {}},
            filter=build_scope_filter(scope),
            limit=2,
            output_fields=["chunk_key"],
            consistency_level="Strong",
            timeout=60,
        )
        assert any(hit["entity"]["chunk_key"] == "invoice" for hit in sparse[0])
        hits = retriever.search_hybrid("报销需要什么材料", [1.0, 0.0, 0.0], scope, 2)
        assert hits and hits[0].chunk_key == "invoice"
        assert all(hit.document_version_id == 201 and hit.score_type == "rrf" for hit in hits)
        assert retriever.search_dense([1.0, 0.0, 0.0], SearchScope(2, [201]), 2) == []
        writer.delete_version(201)
        writer.verify_version(201, 0)
        writer.verify_version(202, 1)
    finally:
        # 清理目标来自本测试生成的常量，绝不采用应用 collection 配置。
        assert collection.startswith("rag_it_") and len(collection) == 39
        try:
            if client.has_collection(collection_name=collection, timeout=60):
                client.drop_collection(collection_name=collection, timeout=60)
        finally:
            client.close()
