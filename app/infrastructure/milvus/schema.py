"""Collection 契约；同维度不同模型也不能共享既有向量。"""

import json
from typing import Any

from pymilvus import DataType, Function, FunctionType, MilvusClient


PROFILE_PREFIX = "rag-embedding-profile:"
TEXT_MAX_BYTES = 32768
STRING_LIMITS = {"chunk_key": 64, "text": TEXT_MAX_BYTES, "file_name": 1024, "heading": 4096}
INTEGER_FIELDS = (
    "kb_id",
    "document_id",
    "document_version_id",
    "chunk_index",
    "page_start",
    "page_end",
    "source_start",
    "source_end",
)
OUTPUT_FIELDS = [
    "chunk_key",
    "document_id",
    "document_version_id",
    "text",
    "file_name",
    "heading",
    "page_start",
    "page_end",
]
INDEX_CONTRACTS = {
    "dense_vector": {"index_type": "HNSW", "metric_type": "COSINE"},
    "sparse_vector": {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "BM25"},
    "kb_id": {"index_type": "INVERTED"},
    "document_id": {"index_type": "INVERTED"},
    "document_version_id": {"index_type": "INVERTED"},
}


def build_schema(dimensions: int, profile_fingerprint: str, text_max_bytes: int = TEXT_MAX_BYTES) -> Any:
    """创建 schema；BM25 输出字段不由应用填值，AutoID 不由应用指定。"""
    schema = MilvusClient.create_schema(
        auto_id=True,
        enable_dynamic_field=False,
        description=PROFILE_PREFIX + profile_fingerprint,
    )
    schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
    for name in INTEGER_FIELDS:
        schema.add_field(name, DataType.INT64)
    limits = dict(STRING_LIMITS, text=text_max_bytes)
    for name, limit in limits.items():
        options: dict[str, Any] = {"max_length": limit}
        if name == "text":
            options.update(enable_analyzer=True, analyzer_params={"type": "chinese"})
        schema.add_field(name, DataType.VARCHAR, **options)
    schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=dimensions)
    schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(
        Function(
            name="text_bm25",
            input_field_names=["text"],
            output_field_names=["sparse_vector"],
            function_type=FunctionType.BM25,
        )
    )
    return schema


def _as_bool(value: Any) -> bool:
    return value is True or str(value).lower() == "true"


def _enum_equal(value: Any, expected: Any) -> bool:
    try:
        return int(value) == int(expected)
    except (ValueError, TypeError):
        return str(value).upper().split(".")[-1] == expected.name


def schema_mismatch(
    description: dict[str, Any], dimensions: int, fingerprint: str, text_max_bytes: int = TEXT_MAX_BYTES
) -> str | None:
    """兼容 SDK 对枚举/JSON 参数的表示差异，但缺失关键契约时拒绝使用。"""
    if description.get("description") != PROFILE_PREFIX + fingerprint:
        return (
            "当前 Embedding profile（向量化配置）与既有 collection 指纹不一致；"
            "请核对 EMBEDDING_PROVIDER、QWEN_EMBEDDING_MODEL、QWEN_EMBEDDING_DIMENSIONS "
            "和 EMBEDDING_REVISION。请恢复原配置；如需更换模型，请改用新的 MILVUS_COLLECTION "
            "并重新入库。"
        )
    if not _as_bool(description.get("auto_id")):
        return "collection 必须启用 AutoID"
    if _as_bool(description.get("enable_dynamic_field", False)):
        return "collection 必须关闭动态字段"
    fields = {field["name"]: field for field in description.get("fields", [])}
    expected = {
        "id": DataType.INT64,
        **dict.fromkeys(INTEGER_FIELDS, DataType.INT64),
        **dict.fromkeys(STRING_LIMITS, DataType.VARCHAR),
        "dense_vector": DataType.FLOAT_VECTOR,
        "sparse_vector": DataType.SPARSE_FLOAT_VECTOR,
    }
    if set(fields) != set(expected):
        return "collection 字段与应用 schema 不一致"
    for name, dtype in expected.items():
        if not _enum_equal(fields[name].get("type", fields[name].get("dtype")), dtype):
            return f"字段 {name} 类型不匹配"
    if not _as_bool(fields["id"].get("is_primary")):
        return "id 必须为主键"
    try:
        if int(fields["dense_vector"].get("params", {}).get("dim", -1)) != dimensions:
            return "dense_vector 维度不匹配"
        for name, limit in dict(STRING_LIMITS, text=text_max_bytes).items():
            if int(fields[name].get("params", {}).get("max_length", 0)) != limit:
                return f"字段 {name} 的字节长度配置不匹配"
    except (TypeError, ValueError):
        return "collection 字段参数格式无效"
    params = fields["text"].get("params", {})
    if not _as_bool(params.get("enable_analyzer", fields["text"].get("enable_analyzer"))):
        return "text 未启用 analyzer"
    analyzer = params.get("analyzer_params", fields["text"].get("analyzer_params"))
    if isinstance(analyzer, str):
        try:
            analyzer = json.loads(analyzer)
        except ValueError:
            return "analyzer 配置无法解析"
    if analyzer != {"type": "chinese"}:
        return "中文 analyzer 配置不匹配"
    functions = description.get("functions", [])
    matches = [
        function
        for function in functions
        if (
            function.get("name") == "text_bm25"
            and function.get("input_field_names") == ["text"]
            and function.get("output_field_names") == ["sparse_vector"]
            and _enum_equal(function.get("type", function.get("function_type")), FunctionType.BM25)
        )
    ]
    if len(matches) != 1:
        return "BM25 Function 配置不匹配"
    return None
