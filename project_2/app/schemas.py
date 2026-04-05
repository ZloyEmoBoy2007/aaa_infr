from typing import Literal

from pydantic import BaseModel, Field, field_validator


class EmbedRequest(BaseModel):
    text: str = Field(..., description="Input text for embedding")

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("text must not be empty")
        return value


class EmbedResponse(BaseModel):
    embedding: list[float] = Field(..., description="Embedding vector")


class HealthResponse(BaseModel):
    status: Literal["ok", "error"]
    model_name: str
    loaded: bool
