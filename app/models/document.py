from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

Platform = Literal["aido_rover", "sentinel_prime_ai", "fari", "senpai", "aido_humanoid"]
DocType = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,39}$")]
Version = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,39}$")]


class Receipt(BaseModel):
    document_id: UUID
    document_version_id: UUID
    job_id: UUID
    duplicate: bool


class Revision(BaseModel):
    document_version_id: UUID
    job_id: UUID
    version: str
    filename: str
    effective_date: AwareDatetime
    created_at: AwareDatetime
    content_hash: str
    chunk_count: int
    is_active: bool


class DocumentSummary(BaseModel):
    document_id: UUID
    platform: Platform
    doc_type: DocType
    created_at: AwareDatetime
    active_version: Revision


class DocumentDetail(DocumentSummary):
    versions: list[Revision]


class DocumentPage(BaseModel):
    items: list[DocumentSummary]
    next_cursor: str | None


class PagePosition(BaseModel):
    created_at: AwareDatetime
    id: UUID
    platform: Platform | None
    doc_type: DocType | None
    active_version: Version | None


class JobResult(BaseModel):
    chunk_count: int


class JobStatus(BaseModel):
    job_id: UUID
    document_id: UUID
    document_version_id: UUID
    state: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    progress: int = Field(ge=0, le=100)
    attempts: int
    result: JobResult | None
    error: str | None
    created_at: AwareDatetime


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=2000)
    platform: Platform


class Citation(BaseModel):
    chunk_id: UUID
    document_version_id: UUID
    title: str
    version: str
    section_path: str
    page: int


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    grounded: bool
    refusal_reason: str | None
