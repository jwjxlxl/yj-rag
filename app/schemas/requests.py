from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints


def positive_id(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("ID 必须为正整数或正整数字符串")
    if isinstance(value, str) and (not value.isascii() or not value.isdecimal()):
        raise ValueError("ID 必须为正整数")
    number = int(value)
    if not 0 < number <= 9223372036854775807:
        raise ValueError("ID 超出有效范围")
    return number


PositiveID = Annotated[int, BeforeValidator(positive_id)]
ChunkKey = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class KnowledgeBaseCreate(RequestModel):
    name: str = Field(min_length=1, max_length=200)


class QuestionRequest(RequestModel):
    question: str = Field(min_length=1, max_length=4000)
    top_n: int | None = Field(default=None, ge=1, le=20, strict=True)
    document_ids: list[PositiveID] | None = Field(default=None, max_length=500)


class RetrievalRequest(QuestionRequest):
    mode: Literal["hybrid", "dense"] = "hybrid"


class GenerationRequest(RequestModel):
    question: str = Field(min_length=1, max_length=4000)
    chunk_keys: list[ChunkKey] = Field(max_length=20)
