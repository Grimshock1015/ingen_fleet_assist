"""PostgreSQL document history. Only active_chunks() feeds current retrieval."""

from datetime import datetime
from uuid import UUID, uuid4

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    LargeBinary,
    Select,
    UniqueConstraint,
    func,
    select,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    type_annotation_map = {datetime: DateTime(timezone=True)}


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("platform", "doc_type", "source_key"),
        Index("ix_document_page", "created_at", "id", postgresql_where=text("deleted_at IS NULL")),
    )
    id: Mapped[UUID] = mapped_column(primary_key=True)
    platform: Mapped[str]
    doc_type: Mapped[str]
    source_key: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    deleted_at: Mapped[datetime | None]


class DocumentVersion(Base):
    __tablename__ = "document_versions"
    __table_args__ = (
        UniqueConstraint("document_id", "version"),
        UniqueConstraint("document_id", "content_hash"),
        Index("uq_current_version", "document_id", unique=True, postgresql_where=text("is_active")),
    )
    id: Mapped[UUID] = mapped_column(primary_key=True)
    document_id: Mapped[UUID] = mapped_column(ForeignKey("documents.id"))
    filename: Mapped[str]
    version: Mapped[str]
    content_hash: Mapped[str]
    original: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)
    effective_date: Mapped[datetime]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    is_active: Mapped[bool]
    chunk_count: Mapped[int] = mapped_column(CheckConstraint("chunk_count > 0"))


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (UniqueConstraint("document_version_id", "ordinal"),)
    id: Mapped[UUID] = mapped_column(primary_key=True)
    document_version_id: Mapped[UUID] = mapped_column(ForeignKey("document_versions.id"))
    ordinal: Mapped[int]
    section_path: Mapped[str]
    page: Mapped[int] = mapped_column(CheckConstraint("page > 0"))
    text: Mapped[str]
    token_count: Mapped[int] = mapped_column(CheckConstraint("token_count > 0"))
    content_hash: Mapped[str]


class ChunkEmbedding(Base):
    """Visibility and scalar filters come from the authoritative revision and document."""

    __tablename__ = "chunk_embeddings"
    chunk_id: Mapped[UUID] = mapped_column(ForeignKey("chunks.id"), primary_key=True)
    model: Mapped[str] = mapped_column(primary_key=True)
    model_version: Mapped[str] = mapped_column(primary_key=True)
    content_hash: Mapped[str]
    embedding: Mapped[list[float]] = mapped_column(VECTOR(384))


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    document_version_id: Mapped[UUID] = mapped_column(
        ForeignKey("document_versions.id"), unique=True
    )
    state: Mapped[str] = mapped_column(
        CheckConstraint("state IN ('queued','running','succeeded','failed','cancelled')")
    )
    progress: Mapped[int] = mapped_column(CheckConstraint("progress BETWEEN 0 AND 100"))
    attempts: Mapped[int]
    error: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


def active_chunks() -> Select[tuple[Chunk, DocumentVersion, Document]]:
    """Always apply both visibility predicates before ranking or filtering by platform."""
    return (
        select(Chunk, DocumentVersion, Document)
        .select_from(Chunk)
        .join(DocumentVersion, Chunk.document_version_id == DocumentVersion.id)
        .join(Document, DocumentVersion.document_id == Document.id)
        .where(Document.deleted_at.is_(None), DocumentVersion.is_active)
    )
