"""临时上传与原文件保管，所有删除/移动路径必须留在配置的存储根目录内。"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from app.core.exceptions import DomainError


@dataclass(frozen=True)
class StoredUpload:
    path: Path
    original_name: str
    suffix: str
    sha256: str
    size_bytes: int


class FileStorage:
    def __init__(self, settings) -> None:
        self.root = Path(settings.upload_dir).resolve()
        self.max_bytes = settings.max_upload_mb * 1024 * 1024

    def _inside_root(self, path: Path) -> Path:
        resolved = Path(path).resolve()
        if resolved == self.root or not resolved.is_relative_to(self.root):
            raise DomainError("INVALID_STORAGE_PATH", "文件路径不属于存储目录", status_code=400)
        return resolved

    def save_temporary(self, upload) -> StoredUpload:
        """边读取边限量计数；调用方仍须在 multipart 解析前限制请求体总大小。"""
        filename = PurePosixPath((upload.filename or "").replace("\\", "/")).name
        suffix = Path(filename).suffix.lower()
        if suffix not in {".txt", ".md", ".pdf", ".docx"}:
            raise DomainError("UNSUPPORTED_FILE_TYPE", "仅支持 txt、md、pdf、docx 文件", status_code=415)
        if len(filename) > 255 or len(filename.encode("utf-8")) > 1000:
            raise DomainError("INVALID_FILE_NAME", "文件名称过长", status_code=422)
        if any(ord(char) < 32 for char in filename):
            raise DomainError("INVALID_FILE_NAME", "文件名称包含无效控制字符", status_code=422)
        temporary = self._inside_root(self.root / "tmp" / f"{uuid.uuid4().hex}{suffix}")
        digest = hashlib.sha256()
        size = 0
        try:
            temporary.parent.mkdir(parents=True, exist_ok=True)
            with temporary.open("xb") as destination:
                while block := upload.file.read(64 * 1024):
                    size += len(block)
                    if size > self.max_bytes:
                        raise DomainError("FILE_TOO_LARGE", "上传文件超过大小上限", status_code=413)
                    digest.update(block)
                    destination.write(block)
            if size == 0:
                raise DomainError("EMPTY_FILE", "上传文件为空", status_code=422)
            return StoredUpload(temporary, filename, suffix, digest.hexdigest(), size)
        except DomainError:
            temporary.unlink(missing_ok=True)
            raise
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            raise DomainError(
                "FILE_STORAGE_ERROR", "保存上传文件失败", status_code=503, retryable=True
            ) from exc

    def destination(self, upload: StoredUpload, document_id: int, version_id: int) -> Path:
        """只规划安全目标路径，便于调用方先持久化路径再移动文件。"""
        if type(document_id) is not int or type(version_id) is not int or min(document_id, version_id) <= 0:
            raise DomainError("INVALID_STORAGE_PATH", "无效的文档或版本 ID", status_code=400)
        if upload.suffix not in {".txt", ".md", ".pdf", ".docx"}:
            raise DomainError("INVALID_STORAGE_PATH", "无效的原文件扩展名", status_code=400)
        return self._inside_root(
            self.root / "originals" / str(document_id) / str(version_id) / f"source{upload.suffix}"
        )

    def promote(self, upload: StoredUpload, document_id: int, version_id: int) -> Path:
        """将已验证文件移动到唯一版本目录，不覆盖现有版本原文件。"""
        source = self._inside_root(upload.path)
        target = self.destination(upload, document_id, version_id)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise DomainError("FILE_ALREADY_EXISTS", "文档版本原文件已存在", status_code=409)
            source.rename(target)
            return target
        except OSError as exc:
            raise DomainError(
                "FILE_STORAGE_ERROR", "保管文档原文件失败", status_code=503, retryable=True
            ) from exc

    def cleanup(self, path: Path | str | None) -> None:
        """只清理指定文件；不递归删除目录，也不追踪到根目录之外。"""
        if path is None:
            return
        target = self._inside_root(Path(path))
        try:
            target.unlink(missing_ok=True)
        except OSError as exc:
            raise DomainError(
                "FILE_STORAGE_ERROR", "清理文件失败，可稍后重试", status_code=503, retryable=True
            ) from exc

    def resolve(self, path: Path | str) -> Path:
        """原文件下载同样验证持久化路径，不将数据库字符串直接作为任意文件路径。"""
        return self._inside_root(Path(path))
