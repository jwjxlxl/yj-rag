"""回答模型只接收服务端已经验证的上下文。"""

from typing import Protocol

from app.models.domain import ChatResult


class ChatProvider(Protocol):
    def generate(
        self, question: str, contexts: list[dict], *, deadline: float | None = None
    ) -> ChatResult: ...

    def close(self) -> None: ...
