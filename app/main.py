"""应用工厂：uvicorn app.main:create_app --factory。"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

import anyio
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException

from app.controllers import (
    document_controller,
    generation_controller,
    health_controller,
    knowledge_base_controller,
    qa_controller,
    retrieval_controller,
    upload_controller,
)
from app.core.config import Settings
from app.core.container import build_container
from app.core.exceptions import DomainError
from app.core.middleware import BodyLimitMiddleware, RequestIDMiddleware

logger = logging.getLogger(__name__)
FRONTEND_PATH = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


def create_app(settings: Settings | None = None, container=None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        runtime = container or await anyio.to_thread.run_sync(build_container, settings)
        app.state.container = runtime
        try:
            yield
        finally:
            if container is None:
                await anyio.to_thread.run_sync(runtime.close)

    app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(
        BodyLimitMiddleware,
        max_bytes=settings.max_request_body_mb * 1024 * 1024,
        temp_dir=str(settings.upload_dir / "request-bodies"),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allow_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Idempotency-Key"],
        expose_headers=["X-Request-ID", "Idempotency-Key"],
    )
    app.add_middleware(RequestIDMiddleware)

    @app.get("/", include_in_schema=False)
    def frontend():
        # 只暴露明确的页面文件，不能把工程根目录挂载为静态目录。
        if not FRONTEND_PATH.is_file():
            raise HTTPException(status_code=404)
        return FileResponse(FRONTEND_PATH, media_type="text/html")

    def error_response(request, code, message, status, retryable=False, details=None):
        return JSONResponse(
            {
                "request_id": getattr(request.state, "request_id", ""),
                "error": {"code": code, "message": message, "retryable": retryable, **(details or {})},
            },
            status_code=status,
        )

    @app.exception_handler(DomainError)
    async def domain_error(request: Request, exc: DomainError):
        logger.warning("request=%s code=%s status=%s", request.state.request_id, exc.code, exc.status_code)
        return error_response(request, exc.code, exc.message, exc.status_code, exc.retryable, exc.details)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # 不回显 input，避免把正文或未知字段中的凭据写入错误响应。
        fields = [{"location": list(item["loc"]), "type": item["type"]} for item in exc.errors()]
        return error_response(
            request, "VALIDATION_ERROR", "请求参数不符合接口要求", 422, details={"fields": fields}
        )

    @app.exception_handler(SQLAlchemyError)
    async def database_error(request: Request, exc: SQLAlchemyError):
        logger.error("request=%s database operation failed", request.state.request_id)
        return error_response(request, "MYSQL_UNAVAILABLE", "元数据服务暂时不可用", 503, True)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return error_response(request, "HTTP_ERROR", "请求无法处理", exc.status_code)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        logger.error("request=%s unhandled error type=%s", request.state.request_id, type(exc).__name__)
        return error_response(request, "INTERNAL_ERROR", "服务器内部错误", 500)

    for controller in (
        knowledge_base_controller,
        upload_controller,
        document_controller,
        retrieval_controller,
        generation_controller,
        qa_controller,
        health_controller,
    ):
        app.include_router(controller.router, prefix="/api/v1")
    return app
