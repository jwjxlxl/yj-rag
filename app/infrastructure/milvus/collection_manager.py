"""Collection 生命周期：创建、契约校验、建索引、加载。"""

from pymilvus import MilvusClient

from app.core.exceptions import DomainError
from app.infrastructure.milvus._common import call_timeout, unavailable
from app.infrastructure.milvus.schema import INDEX_CONTRACTS, build_schema, schema_mismatch


class CollectionManager:
    def __init__(self, client, settings):
        self.client = client
        self.settings = settings
        self.collection = settings.milvus_collection

    def ensure_collection(self, profile) -> None:
        """幂等初始化；已有数据不兼容时失败，不尝试删除或重建。"""
        timeout = call_timeout(self.settings)
        fingerprint = profile.fingerprint
        try:
            if not self.client.has_collection(collection_name=self.collection, timeout=timeout):
                try:
                    self.client.create_collection(
                        collection_name=self.collection,
                        schema=build_schema(
                            profile.dimensions, fingerprint, self.settings.milvus_text_max_bytes
                        ),
                        consistency_level="Strong",
                        timeout=timeout,
                    )
                except Exception:
                    if not self.client.has_collection(collection_name=self.collection, timeout=timeout):
                        raise
            description = self.client.describe_collection(collection_name=self.collection, timeout=timeout)
            mismatch = schema_mismatch(
                description, profile.dimensions, fingerprint, self.settings.milvus_text_max_bytes
            )
            if mismatch:
                raise DomainError("COLLECTION_SCHEMA_MISMATCH", mismatch, status_code=503)
            self.ensure_indexes()
            self.ensure_loaded()
        except DomainError:
            raise
        except Exception as exc:
            raise unavailable() from exc

    def _index_descriptions(self) -> list[dict]:
        names = self.client.list_indexes(collection_name=self.collection, timeout=call_timeout(self.settings))
        return [
            self.client.describe_index(
                collection_name=self.collection, index_name=name, timeout=call_timeout(self.settings)
            )
            for name in names
        ]

    def ensure_indexes(self) -> None:
        """校验索引参数；允许缺失索引创建，不覆盖已有冲突索引。"""
        try:
            descriptions = self._index_descriptions()
            for field, expected in INDEX_CONTRACTS.items():
                existing = [index for index in descriptions if index.get("field_name") == field]
                if not existing:
                    params = MilvusClient.prepare_index_params()
                    options = dict(expected)
                    if field == "dense_vector":
                        options["params"] = {"M": 16, "efConstruction": 200}
                    params.add_index(field_name=field, index_name=f"idx_{field}", **options)
                    try:
                        self.client.create_index(
                            collection_name=self.collection,
                            index_params=params,
                            timeout=call_timeout(self.settings),
                        )
                    except Exception:
                        # 重读后验证，兼容启动竞争但不吞掉不一致的索引。
                        existing = [
                            index for index in self._index_descriptions() if index.get("field_name") == field
                        ]
                        if not existing:
                            raise
                    else:
                        existing = [
                            index for index in self._index_descriptions() if index.get("field_name") == field
                        ]
                if not existing or any(
                    any(str(index.get(key, "")).upper() != value for key, value in expected.items())
                    for index in existing
                ):
                    raise DomainError(
                        "COLLECTION_SCHEMA_MISMATCH", f"字段 {field} 索引配置不匹配", status_code=503
                    )
        except DomainError:
            raise
        except Exception as exc:
            raise unavailable() from exc

    def ensure_loaded(self) -> None:
        try:
            self.client.load_collection(collection_name=self.collection, timeout=call_timeout(self.settings))
        except Exception as exc:
            raise unavailable() from exc

    def is_ready(self) -> bool:
        """检查远端 collection 加载状态，而非只依赖启动时缓存。"""
        try:
            response = self.client.get_load_state(
                collection_name=self.collection, timeout=call_timeout(self.settings)
            )
            state = response.get("state")
            return getattr(state, "name", str(state)).lower().split(".")[-1] == "loaded" or state == 3
        except Exception:
            return False
