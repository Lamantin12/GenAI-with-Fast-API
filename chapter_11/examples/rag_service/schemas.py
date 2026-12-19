from pydantic import BaseModel


class TextModelRequest(BaseModel):
    prompt: str
    temperature: float = 0.7


class TextModelResponse(BaseModel):
    content: str
    ip: str | None
