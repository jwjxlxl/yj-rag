"""构建数据库作用域明确的客户端，并为不可盲重放的 Insert 配置 RPC deadline。"""

import json

from pymilvus import MilvusClient

from app.core.exceptions import DomainError
from app.infrastructure.milvus._common import unavailable


def grpc_options(settings) -> dict:
    """公开 channel 选项：关闭传输重试，以默认 RPC deadline 替代 insert timeout。

    PyMilvus 2.6.18 在 numeric timeout 下忽略 retry_times 上限。写入必须传
    timeout=None + retry_times=0，由此处约束单次 RPC，避免 AutoID 插入被重放。
    DescribeCollection 是 insert 首次填充 schema 缓存时可能触发的读取。
    """
    duration = f"{float(settings.milvus_timeout_seconds):.9f}s"
    service = "milvus.proto.milvus.MilvusService"
    return {
        "grpc.enable_retries": 0,
        "grpc.service_config": json.dumps(
            {
                "methodConfig": [
                    {
                        "name": [
                            {"service": service, "method": "Insert"},
                            {"service": service, "method": "DescribeCollection"},
                        ],
                        "timeout": duration,
                    }
                ],
            }
        ),
    }


def create_milvus_client(settings) -> MilvusClient:
    """准备目标数据库后创建独立客户端，连接失败不泄露 URI 或 token。"""
    token = settings.milvus_token
    if hasattr(token, "get_secret_value"):
        token = token.get_secret_value()
    kwargs = {
        "uri": settings.milvus_uri,
        "token": token or "",
        "timeout": getattr(settings, "milvus_timeout_seconds", 20),
        "grpc_options": grpc_options(settings),
    }
    bootstrap = None
    try:
        bootstrap = MilvusClient(**kwargs, db_name="default")
        database = settings.milvus_db_name
        if database not in bootstrap.list_databases():
            try:
                bootstrap.create_database(db_name=database)
            except Exception:
                # 多进程启动可能同时创建同一数据库；只有确认存在才继续。
                if database not in bootstrap.list_databases():
                    raise
        return MilvusClient(**kwargs, db_name=database)
    except DomainError:
        raise
    except Exception as exc:
        raise unavailable() from exc
    finally:
        if bootstrap is not None:
            try:
                bootstrap.close()
            except Exception:
                # 关闭启动连接不应掩盖主调用结果。
                pass
