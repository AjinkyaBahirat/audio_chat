"""
Pydantic models for request/response schemas.
"""
from pydantic import BaseModel
from typing import Optional, Literal


class ChatMessage(BaseModel):
    """A single chat message."""
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    """Request for text-based chat."""
    message: str
    conversation_id: Optional[str] = None


class ChatResponse(BaseModel):
    """Response from text-based chat."""
    response: str
    conversation_id: str


class TranscriptionResponse(BaseModel):
    """Response from STT service."""
    text: str
    language: Optional[str] = None


class TTSRequest(BaseModel):
    """Request for text-to-speech."""
    text: str
    voice: Optional[str] = None


class ProviderInfo(BaseModel):
    """Information about the current LLM provider."""
    provider: str
    model: str
    status: str
