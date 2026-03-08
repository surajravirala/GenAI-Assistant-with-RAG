from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    sessionId: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=2000)

    @field_validator("sessionId", "message")
    @classmethod
    def strip_non_empty(cls, value):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be empty")
        return cleaned


class ChatResponse(BaseModel):
    reply: str
    tokensUsed: int = Field(ge=0)
    retrievedChunks: int = Field(ge=0)
