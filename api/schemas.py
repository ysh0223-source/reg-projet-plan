"""FastAPI 요청/응답 Pydantic 모델."""
from pydantic import BaseModel, Field
from typing import List, Optional


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500, description="검색 질문")
    top_k: Optional[int] = Field(default=5, ge=1, le=20, description="검색 결과 수")
    category: Optional[str] = Field(default="all", description="필터 카테고리: all | korean_terms | tech_guide | business_report")


class ContextItem(BaseModel):
    text: str
    score: float
    source: str


class SearchResponse(BaseModel):
    query: str
    answer: str
    sources: List[str]
    contexts: List[ContextItem]


class UploadResponse(BaseModel):
    filename: str
    chunks_created: int
    status: str


class HealthResponse(BaseModel):
    status: str
    index_vector_count: int
