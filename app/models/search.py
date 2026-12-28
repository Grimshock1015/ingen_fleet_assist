from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from app.models.document import DocType, Platform


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=1000)
    platform: Platform
    doc_type: DocType | None = None
    document_id: UUID | None = None
    document_version_id: UUID | None = None
    top_k: int = Field(default=5, ge=1, le=20, strict=True)


class SearchHit(BaseModel):
    chunk_id: UUID
    document_id: UUID
    document_version_id: UUID
    platform: Platform
    doc_type: str
    filename: str
    version: str
    effective_date: AwareDatetime
    section_path: str
    page: int
    text: str
    score: float = Field(description="Ranking score within this response, not a probability")
    exact_code_match: bool


class SearchResponse(BaseModel):
    results: list[SearchHit]
    degraded: bool
    degraded_reason: (
        Literal["embedding_unavailable", "vector_unavailable", "incomplete_index"] | None
    )
