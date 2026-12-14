"""Milvus SDK 边界测试；不连接真实向量数据库、不创建用户 collection。"""

import copy
import json
import time
from unittest.mock import MagicMock
from types import SimpleNamespace

import pytest
import grpc
from pymilvus import MilvusClient
from pymilvus.decorators import retry_on_rpc_failure
from pymilvus.exceptions import MilvusException

from app.core.config import Settings
from app.core.exceptions import DomainError
from app.infrastructure.milvus.collection_manager import CollectionManager
from app.infrastructure.milvus.client_factory import create_milvus_client, grpc_options
from app.infrastructure.milvus.schema import INDEX_CONTRACTS, build_schema, schema_mismatch
from app.infrastructure.milvus.vector_retriever import VectorRetriever, build_scope_filter
from app.infrastructure.milvus.vector_writer import VectorWriter
from app.models.domain import EmbeddingProfile, SearchScope


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        qwen_embedding_dimensions=3,
        chunk_length_unit="characters",
        milvus_insert_batch_size=2,
    )


@pytest.fixture
def profile():
    return EmbeddingProfile(provider="qwen_online", model="test-embedding", dimensions=3)


@pytest.fixture
def vector_record():
    return {
        "kb_id": 1,
        "document_id": 2,
        "document_version_id": 3,
        "chunk_index": 0,
        "page_start": 1,
        "page_end": 1,
        "source_start": 0,
        "source_end": 4,
        "chunk_key": "a" * 64,
        "text": "测试知识",
        "file_name": "test.pdf",
        "heading": "标题",
        "dense_vector": [0.1, 0.2, 0.3],
    }


def mock_existing(client, profile):
    client.has_collection.return_value = True
    client.describe_collection.return_value = build_schema(3, profile.fingerprint).to_dict()
    descriptions = {
        f"idx_{field}": dict(field_name=field, **contract) for field, contract in INDEX_CONTRACTS.items()
    }
    client.list_indexes.return_value = list(descriptions)
    client.describe_index.side_effect = lambda **kw: descriptions[kw["index_name"]]
    return descriptions


def test_schema_has_auto_id_native_bm25_chinese_analyzer(profile):
    data = build_schema(3, profile.fingerprint).to_dict()
    assert data["auto_id"] is True
    assert schema_mismatch(data, 3, profile.fingerprint) is None
    fields = {field["name"]: field for field in data["fields"]}
    assert fields["text"]["params"]["enable_analyzer"] is True
    assert json.loads(fields["text"]["params"]["analyzer_params"]) == {"type": "chinese"}
    assert data["functions"][0]["output_field_names"] == ["sparse_vector"]


@pytest.mark.parametrize("mutation", ["model", "dimension", "analyzer", "auto_id", "function"])
def test_schema_rejects_incompatible_existing_collection(profile, mutation):
    data = build_schema(3, profile.fingerprint).to_dict()
    if mutation == "model":
        data["description"] = "different-model-even-with-same-dimension"
    elif mutation == "dimension":
        next(f for f in data["fields"] if f["name"] == "dense_vector")["params"]["dim"] = 4
    elif mutation == "analyzer":
        next(f for f in data["fields"] if f["name"] == "text")["params"]["analyzer_params"] = {
            "type": "standard"
        }
    elif mutation == "auto_id":
        data["auto_id"] = False
    else:
        data["functions"] = []
    assert schema_mismatch(data, 3, profile.fingerprint)


def test_manager_validates_existing_without_recreating(settings, profile):
    client = MagicMock()
    mock_existing(client, profile)
    CollectionManager(client, settings).ensure_collection(profile)
    client.create_collection.assert_not_called()
    client.create_index.assert_not_called()
    client.load_collection.assert_called_once()


def test_manager_creates_collection_and_indexes(settings, profile):
    client = MagicMock()
    descriptions = mock_existing(client, profile)
    client.has_collection.return_value = False
    client.list_indexes.side_effect = [[], *([list(descriptions)] * len(INDEX_CONTRACTS))]
    CollectionManager(client, settings).ensure_collection(profile)
    client.create_collection.assert_called_once()
    assert client.create_index.call_count == len(INDEX_CONTRACTS)
    assert client.create_collection.call_args.kwargs["consistency_level"] == "Strong"


def test_manager_handles_collection_creation_race_by_verifying_schema(settings, profile):
    client = MagicMock()
    mock_existing(client, profile)
    client.has_collection.side_effect = [False, True]
    client.create_collection.side_effect = RuntimeError("already exists")
    CollectionManager(client, settings).ensure_collection(profile)
    client.load_collection.assert_called_once()


@pytest.mark.parametrize(
    "remote_description",
    [None, "", "https://remote-user:remote-password@example.invalid?key=remote-api-key"],
)
def test_profile_mismatch_error_explains_configuration_without_remote_details(profile, remote_description):
    data = build_schema(3, profile.fingerprint).to_dict()
    data["description"] = remote_description
    message = schema_mismatch(data, 3, profile.fingerprint)
    for field in (
        "EMBEDDING_PROVIDER",
        "QWEN_EMBEDDING_MODEL",
        "QWEN_EMBEDDING_DIMENSIONS",
        "EMBEDDING_REVISION",
        "MILVUS_COLLECTION",
    ):
        assert field in message
    assert "重新入库" in message
    assert "恢复原配置" in message
    assert "remote-" not in message
    assert "example.invalid" not in message
    data["description"] = "another-incompatible-description"
    assert message == schema_mismatch(data, 3, profile.fingerprint)


def test_manager_fails_closed_on_wrong_model(settings, profile):
    client = MagicMock()
    mock_existing(client, profile)
    client.describe_collection.return_value["description"] = "other"
    with pytest.raises(DomainError) as error:
        CollectionManager(client, settings).ensure_collection(profile)
    assert error.value.code == "COLLECTION_SCHEMA_MISMATCH"
    assert error.value.status_code == 503
    # 不兼容时只做存在性/结构读取，禁止创建、删除、索引、加载或改写集合。
    assert [call[0] for call in client.mock_calls] == ["has_collection", "describe_collection"]


def test_manager_fails_closed_on_wrong_index_metric(settings, profile):
    client = MagicMock()
    descriptions = mock_existing(client, profile)
    descriptions["idx_dense_vector"]["metric_type"] = "L2"
    with pytest.raises(DomainError) as error:
        CollectionManager(client, settings).ensure_collection(profile)
    assert error.value.code == "COLLECTION_SCHEMA_MISMATCH"
    client.drop_index.assert_not_called()


def test_manager_reports_connection_error_without_secret_details(settings, profile):
    client = MagicMock()
    client.has_collection.side_effect = RuntimeError("secret-uri-and-token")
    with pytest.raises(DomainError) as error:
        CollectionManager(client, settings).ensure_collection(profile)
    assert error.value.code == "MILVUS_UNAVAILABLE"
    assert "secret" not in str(error.value)


def test_writer_batches_and_returns_auto_ids_without_sending_id(settings, vector_record):
    client = MagicMock()
    client.insert.side_effect = [{"insert_count": 2, "ids": [100, 101]}, {"insert_count": 1, "ids": [102]}]
    records = [dict(vector_record, chunk_key=str(index), chunk_index=index) for index in range(3)]
    ids = VectorWriter(client, settings).insert_chunks(3, records)
    assert ids == [100, 101, 102]
    assert client.insert.call_count == 2
    for call in client.insert.call_args_list:
        assert all("id" not in row and "sparse_vector" not in row for row in call.kwargs["data"])
        assert call.kwargs["timeout"] is None
        assert call.kwargs["retry_times"] == 0
        assert call.kwargs["retry_on_rate_limit"] is False
    client.flush.assert_not_called()


@pytest.mark.parametrize(
    "changes",
    [
        {"id": 5},
        {"sparse_vector": {1: 2.0}},
        {"dense_vector": [1.0, 2.0]},
        {"dense_vector": [1.0, float("nan"), 2.0]},
        {"text": " "},
        {"document_version_id": 999},
        {"kb_id": "1 OR true"},
        {"source_start": -1},
    ],
)
def test_writer_rejects_invalid_records_before_sdk_call(settings, vector_record, changes):
    client = MagicMock()
    with pytest.raises(DomainError):
        VectorWriter(client, settings).insert_chunks(3, [dict(vector_record, **changes)])
    client.insert.assert_not_called()


def test_writer_checks_utf8_bytes_not_character_count(settings, vector_record):
    settings.milvus_text_max_bytes = 6
    client = MagicMock()
    with pytest.raises(DomainError):
        VectorWriter(client, settings).insert_chunks(3, [dict(vector_record, text="中文字符")])
    client.insert.assert_not_called()


def test_writer_rejects_duplicate_chunk_keys(settings, vector_record):
    client = MagicMock()
    with pytest.raises(DomainError):
        VectorWriter(client, settings).insert_chunks(3, [vector_record, copy.deepcopy(vector_record)])
    client.insert.assert_not_called()


def test_writer_does_not_retry_uncertain_insert(settings, vector_record):
    client = MagicMock()
    client.insert.side_effect = TimeoutError("possibly committed")
    with pytest.raises(DomainError) as error:
        VectorWriter(client, settings).insert_chunks(3, [vector_record])
    assert error.value.code == "MILVUS_WRITE_UNCERTAIN"
    client.insert.assert_called_once()
    client.delete.assert_not_called()


def test_writer_rejects_missing_auto_ids(settings, vector_record):
    client = MagicMock()
    client.insert.return_value = {"insert_count": 1, "ids": []}
    with pytest.raises(DomainError) as error:
        VectorWriter(client, settings).insert_chunks(3, [vector_record])
    assert error.value.code == "MILVUS_WRITE_UNCERTAIN"


def test_verification_uses_strong_and_unique_count(settings):
    client = MagicMock()
    client.query.return_value = [{"count(*)": 2}]
    writer = VectorWriter(client, settings)
    writer.verify_version(3, 2)
    assert client.query.call_args.kwargs["consistency_level"] == "Strong"
    assert client.query.call_args.kwargs["filter"] == "document_version_id == 3"
    with pytest.raises(DomainError) as error:
        writer.verify_version(3, 4)
    assert error.value.code == "MILVUS_VERSION_INCOMPLETE"


def test_delete_uses_version_and_checks_visibility(settings):
    client = MagicMock()
    client.query.return_value = [{"count(*)": 0}]
    VectorWriter(client, settings).delete_version(3)
    assert client.delete.call_args.kwargs["filter"] == "document_version_id == 3"
    client.query.assert_called_once()


def test_expired_deadline_does_not_issue_insert(settings, vector_record):
    client = MagicMock()
    with pytest.raises(DomainError) as error:
        VectorWriter(client, settings).insert_chunks(3, [vector_record], deadline=time.monotonic() - 1)
    assert error.value.code == "UPLOAD_TIMEOUT"
    client.insert.assert_not_called()


def test_writer_checks_deadline_after_rpc(settings, vector_record, monkeypatch):
    client = MagicMock()
    client.insert.return_value = {"insert_count": 1, "ids": [100]}
    ticks = iter([10.0, 20.0])
    monkeypatch.setattr("app.infrastructure.milvus._common.time.monotonic", lambda: next(ticks, 20.0))
    with pytest.raises(DomainError) as error:
        VectorWriter(client, settings).insert_chunks(3, [vector_record], deadline=15.0)
    assert error.value.code == "UPLOAD_TIMEOUT"
    client.insert.assert_called_once()


def test_grpc_options_bound_single_insert_and_disable_transport_retry(settings):
    options = grpc_options(settings)
    assert options["grpc.enable_retries"] == 0
    config = json.loads(options["grpc.service_config"])
    method = config["methodConfig"][0]
    assert float(method["timeout"].removesuffix("s")) == settings.milvus_timeout_seconds
    assert {name["method"] for name in method["name"]} == {"Insert", "DescribeCollection"}
    assert all(name["service"] == "milvus.proto.milvus.MilvusService" for name in method["name"])


def test_factory_uses_separate_target_database_client_and_rpc_options(settings, monkeypatch):
    settings.milvus_db_name = "test_database"
    bootstrap, target = MagicMock(), MagicMock()
    bootstrap.list_databases.return_value = ["default"]
    constructor = MagicMock(side_effect=[bootstrap, target])
    monkeypatch.setattr("app.infrastructure.milvus.client_factory.MilvusClient", constructor)
    assert create_milvus_client(settings) is target
    bootstrap.create_database.assert_called_once_with(db_name="test_database")
    bootstrap.close.assert_called_once()
    assert constructor.call_args_list[0].kwargs["db_name"] == "default"
    assert constructor.call_args_list[1].kwargs["db_name"] == "test_database"
    assert constructor.call_args_list[1].kwargs["grpc_options"] == grpc_options(settings)


def test_installed_sdk_forwards_none_timeout_and_zero_retries():
    """实际运行 SDK 公共 insert 的调用链，确认没有用构造器默认值替换 None。"""
    connection = MagicMock()
    connection.insert_rows.return_value = SimpleNamespace(insert_count=1, primary_keys=[100], cost=0)
    fake_client = SimpleNamespace(
        _get_connection=lambda: connection,
        _generate_call_context=lambda **kwargs: None,
    )
    result = MilvusClient.insert(
        fake_client,
        "test",
        [{"text": "data"}],
        timeout=None,
        retry_times=0,
        retry_on_rate_limit=False,
    )
    assert result["ids"] == [100]
    forwarded = connection.insert_rows.call_args.kwargs
    assert forwarded["timeout"] is None
    assert forwarded["retry_times"] == 0
    assert forwarded["retry_on_rate_limit"] is False


def test_installed_sdk_retry_wrapper_makes_one_rpc_attempt_with_none_timeout():
    """SDK 升级时必须保持此契约；这里不建立网络连接。"""

    class UnavailableRPC(grpc.RpcError):
        def code(self):
            return grpc.StatusCode.UNAVAILABLE

        def details(self):
            return "simulated unavailable"

        def debug_error_string(self):
            return "simulated unavailable"

    calls = []

    @retry_on_rpc_failure()
    def simulated_rpc(_self, **kwargs):
        calls.append(kwargs)
        raise UnavailableRPC()

    with pytest.raises(MilvusException):
        simulated_rpc(object(), timeout=None, retry_times=0, retry_on_rate_limit=False)
    assert len(calls) == 1


def test_scope_deduplicates_numeric_versions_and_rejects_expression_injection():
    assert build_scope_filter(SearchScope(1, [3, 2, 3])) == "kb_id == 1 and document_version_id in [2,3]"
    with pytest.raises(DomainError):
        build_scope_filter(SearchScope(1, ["3] OR true"]))


def response(version=3):
    return [
        [
            {
                "id": 100,
                "distance": 0.032,
                "entity": {
                    "chunk_key": "a",
                    "document_id": 2,
                    "document_version_id": version,
                    "text": "知识",
                    "file_name": "a.md",
                    "heading": "标题",
                    "page_start": 0,
                    "page_end": 0,
                },
            }
        ]
    ]


def test_hybrid_uses_same_prefilter_and_original_text_for_bm25(settings):
    client = MagicMock()
    client.hybrid_search.return_value = response()
    hits = VectorRetriever(client, settings).search_hybrid(
        "中文型号 X-1", [0.1, 0.2, 0.3], SearchScope(1, [3]), 8
    )
    kwargs = client.hybrid_search.call_args.kwargs
    dense, sparse = kwargs["reqs"]
    assert dense.expr == sparse.expr == "kb_id == 1 and document_version_id in [3]"
    assert dense.anns_field == "dense_vector"
    assert sparse.anns_field == "sparse_vector"
    assert sparse.data == ["中文型号 X-1"]
    assert kwargs["consistency_level"] == "Strong"
    assert kwargs["limit"] == 8
    assert hits[0].score_type == "rrf"
    assert hits[0].document_version_id == 3


def test_dense_search_returns_cosine_score_type(settings):
    client = MagicMock()
    client.search.return_value = response()
    hits = VectorRetriever(client, settings).search_dense([0.1, 0.2, 0.3], SearchScope(1, [3]), 5)
    assert hits[0].score_type == "cosine"
    assert client.search.call_args.kwargs["filter"] == "kb_id == 1 and document_version_id in [3]"


def test_empty_scope_never_falls_back_to_unfiltered_search(settings):
    client = MagicMock()
    retriever = VectorRetriever(client, settings)
    assert retriever.search_hybrid("问题", [0.1, 0.2, 0.3], SearchScope(1, []), 8) == []
    assert retriever.search_dense([0.1, 0.2, 0.3], SearchScope(1, []), 8) == []
    client.search.assert_not_called()
    client.hybrid_search.assert_not_called()


def test_out_of_scope_result_is_rejected(settings):
    client = MagicMock()
    client.search.return_value = response(version=999)
    with pytest.raises(DomainError) as error:
        VectorRetriever(client, settings).search_dense([0.1, 0.2, 0.3], SearchScope(1, [3]), 5)
    assert error.value.code == "MILVUS_RESPONSE_INVALID"
