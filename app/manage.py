"""python -m app.manage reconcile --older-than 600 [--apply]。"""

import argparse
import json

from app.core.config import Settings
from app.core.exceptions import DomainError
from app.infrastructure.database import check_database, create_database
from app.infrastructure.file_storage import FileStorage
from app.infrastructure.milvus.client_factory import create_milvus_client
from app.infrastructure.milvus.vector_writer import VectorWriter
from app.repositories.document_repository import DocumentRepository
from app.services.recovery_service import RecoveryService


def main():
    parser = argparse.ArgumentParser(description="同步入库的显式恢复工具，默认只预览")
    subparsers = parser.add_subparsers(dest="command", required=True)
    reconcile = subparsers.add_parser("reconcile")
    reconcile.add_argument("--older-than", type=float, default=600)
    reconcile.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    engine, sessions = create_database(settings)
    client = None
    try:
        check_database(engine)
        writer = None
        if args.apply:
            client = create_milvus_client(settings)
            writer = VectorWriter(client, settings)
        service = RecoveryService(settings, DocumentRepository(sessions), FileStorage(settings), writer)
        output = service.reconcile(args.older_than, apply=args.apply)
        print(json.dumps({"applied": args.apply, "versions": output}, ensure_ascii=False, indent=2))
        return 1 if any(item["action"] in ("needs_retry", "cleanup_pending") for item in output) else 0
    except DomainError as exc:
        print(json.dumps({"error": {"code": exc.code, "message": exc.message}}, ensure_ascii=False))
        return 1
    except Exception:
        print(
            json.dumps(
                {"error": {"code": "RECOVERY_FAILED", "message": "无法完成恢复，请检查配置及依赖服务"}}
            )
        )
        return 1
    finally:
        if client is not None:
            client.close()
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
