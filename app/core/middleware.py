"""在 multipart 解析前执行请求体限制，支持无 Content-Length 的流式请求。"""

from pathlib import Path
import tempfile
import uuid

import anyio
from starlette.responses import JSONResponse


class RequestIDMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request_id = uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id

        async def with_id(message):
            if message["type"] == "http.response.start":
                message = {
                    **message,
                    "headers": [*message.get("headers", []), (b"x-request-id", request_id.encode())],
                }
            await send(message)

        await self.app(scope, receive, with_id)


class BodyLimitMiddleware:
    def __init__(self, app, max_bytes: int, temp_dir: str):
        self.app = app
        self.max_bytes = max_bytes
        self.temp_dir = Path(temp_dir)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)

        async def reject(code, status, message):
            response = JSONResponse(
                {
                    "request_id": scope.get("state", {}).get("request_id", ""),
                    "error": {"code": code, "message": message, "retryable": False},
                },
                status_code=status,
            )
            await response(scope, receive, send)

        lengths = [v for k, v in scope.get("headers", []) if k.lower() == b"content-length"]
        if lengths:
            try:
                length = int(lengths[0])
                if len(set(lengths)) != 1 or length < 0:
                    raise ValueError
            except ValueError:
                return await reject("INVALID_CONTENT_LENGTH", 400, "请求长度无效")
            if length > self.max_bytes:
                return await reject("FILE_TOO_LARGE", 413, "请求体超过大小上限")

        # 先收取有硬上限的请求体，再交给 Starlette 解析，避免 parser 提前写满磁盘。
        # 小请求留在内存，超过 1MiB 后转到项目临时目录；I/O 在线程池执行。
        await anyio.to_thread.run_sync(lambda: self.temp_dir.mkdir(parents=True, exist_ok=True))
        spool = tempfile.SpooledTemporaryFile(max_size=1024 * 1024, dir=self.temp_dir, mode="w+b")
        try:
            total = 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                body = message.get("body", b"")
                total += len(body)
                if total > self.max_bytes:
                    return await reject("FILE_TOO_LARGE", 413, "请求体超过大小上限")
                await anyio.to_thread.run_sync(spool.write, body)
                if not message.get("more_body", False):
                    break
            await anyio.to_thread.run_sync(spool.seek, 0)
            remaining = total
            completed = False

            async def replay():
                nonlocal remaining, completed
                if completed:
                    return await receive()
                data = await anyio.to_thread.run_sync(spool.read, 64 * 1024)
                remaining -= len(data)
                completed = remaining == 0
                return {"type": "http.request", "body": data, "more_body": not completed}

            await self.app(scope, replay, send)
        finally:
            await anyio.to_thread.run_sync(spool.close)
