"""Pydantic 数据模型定义"""
from typing import Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[dict] = []


class FeedbackRequest(BaseModel):
    session_id: str
    message_id: str
    feedback: str = Field(..., pattern="^(up|down)$")


class FeedbackResponse(BaseModel):
    status: str


class SourceItem(BaseModel):
    chunk_id: int
    parent_id: int
    content: str
    source_doc: str
    score: float


class RetrievalStep(BaseModel):
    step_name: str
    items: list[dict]


class ChatMetadata(BaseModel):
    retrieval_process: list[RetrievalStep] = []
    sources: list[SourceItem] = []
    tokens_used: Optional[int] = None
    latency_ms: Optional[float] = None
