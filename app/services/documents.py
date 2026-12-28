"""Version selection and publication share one transaction with the source, job and chunks."""

import base64
import binascii
import json
from datetime import UTC, datetime
from hashlib import sha256
from uuid import NAMESPACE_URL, UUID, uuid5

from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select, tuple_, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chunk, Document, DocumentVersion, Job
from app.models.document import (
    DocumentDetail,
    DocumentPage,
    DocumentSummary,
    JobResult,
    JobStatus,
    PagePosition,
    Platform,
    Receipt,
    Revision,
)
from app.models.errors import ServiceError
from app.services.indexing import embed_chunks
from app.services.ingestion.parsers import parse, source_key
from app.workers.embedding import EmbeddingUnavailable, EmbeddingWorker


async def ingest(
    db: AsyncSession,
    *,
    worker: EmbeddingWorker | None,
    filename: str,
    media_type: str,
    data: bytes,
    platform: Platform,
    doc_type: str,
    version: str,
    effective_date: datetime,
) -> Receipt:
    if effective_date > datetime.now(UTC):
        raise ServiceError(422, "future_revision", "A revision must already be effective.")
    key = source_key(filename)
    digest = sha256(data).hexdigest()
    # Stable names keep evaluation references reproducible across clean database loads.
    document_id = uuid5(NAMESPACE_URL, json.dumps(["fleet", platform, doc_type, key]))
    version_id = uuid5(document_id, digest)
    passages = await run_in_threadpool(parse, filename, media_type, data)

    async with db.begin():
        # Serialize concurrent initial uploads as well as later revisions of the same manual.
        await db.execute(
            insert(Document)
            .values(id=document_id, platform=platform, doc_type=doc_type, source_key=key)
            .on_conflict_do_nothing(index_elements=[Document.id])
        )
        doc = await db.get_one(Document, document_id, with_for_update=True)
        if doc.deleted_at is not None:
            raise ServiceError(409, "document_deleted", "This source was retired.")
        existing = await db.scalar(select(Job.id).where(Job.document_version_id == version_id))
        if existing:
            return Receipt(
                document_id=doc.id, document_version_id=version_id, job_id=existing, duplicate=True
            )
        revisions = select(DocumentVersion).where(DocumentVersion.document_id == doc.id)
        if await db.scalar(revisions.where(DocumentVersion.version == version)):
            raise ServiceError(409, "version_conflict", "Version already identifies other bytes.")
        active = await db.scalar(revisions.where(DocumentVersion.is_active))
        if active:
            if effective_date <= active.effective_date:
                raise ServiceError(409, "stale_revision", "Use a later effective date.")
            active.is_active = False
            await db.flush()

        db.add(
            DocumentVersion(
                id=version_id,
                document_id=doc.id,
                filename=filename,
                version=version,
                effective_date=effective_date.astimezone(UTC),
                is_active=True,
                content_hash=digest,
                original=data,
                chunk_count=len(passages),
            )
        )
        await db.flush()
        chunks = [
            Chunk(
                id=uuid5(version_id, str(i)),
                document_version_id=version_id,
                ordinal=i,
                section_path=p.section_path,
                page=p.page,
                text=p.text,
                token_count=p.token_count,
                content_hash=p.content_hash,
            )
            for i, p in enumerate(passages)
        ]
        if worker is None:
            raise ServiceError(503, "embedding_unavailable", "Cannot index this revision.")
        try:
            vectors = await embed_chunks(worker, chunks)
        except EmbeddingUnavailable as exc:
            raise ServiceError(503, "embedding_unavailable", "Cannot index this revision.") from exc
        db.add_all(chunks)
        await db.flush()
        db.add_all(vectors)
        job = Job(document_version_id=version_id, state="succeeded", progress=100, attempts=1)
        db.add(job)
        await db.flush()
        return Receipt(
            document_id=doc.id, document_version_id=version_id, job_id=job.id, duplicate=False
        )


def _revision(row: DocumentVersion, job_id: UUID) -> Revision:
    return Revision(
        document_version_id=row.id,
        job_id=job_id,
        version=row.version,
        filename=row.filename,
        effective_date=row.effective_date,
        created_at=row.created_at,
        content_hash=row.content_hash,
        chunk_count=row.chunk_count,
        is_active=row.is_active,
    )


_VISIBLE = (
    select(Document, DocumentVersion, Job.id)
    .select_from(Document)
    .join(DocumentVersion, DocumentVersion.document_id == Document.id)
    .join(Job, Job.document_version_id == DocumentVersion.id)
    .where(Document.deleted_at.is_(None))
)


async def detail(db: AsyncSession, document_id: UUID) -> DocumentDetail:
    rows = (
        await db.execute(
            _VISIBLE.where(Document.id == document_id).order_by(
                DocumentVersion.effective_date.desc()
            )
        )
    ).all()
    if not rows:
        raise ServiceError(404, "document_not_found", "Document not found.")
    doc = rows[0][0]
    history = [_revision(row, job) for _, row, job in rows]
    return DocumentDetail(
        document_id=doc.id,
        platform=doc.platform,
        doc_type=doc.doc_type,
        created_at=doc.created_at,
        active_version=history[0],
        versions=history,
    )


async def list_documents(
    db: AsyncSession,
    platform: Platform | None,
    doc_type: str | None,
    active_version: str | None,
    cursor: str | None,
    limit: int,
) -> DocumentPage:
    query = _VISIBLE.where(DocumentVersion.is_active)
    if platform:
        query = query.where(Document.platform == platform)
    if doc_type:
        query = query.where(Document.doc_type == doc_type)
    if active_version:
        query = query.where(DocumentVersion.version == active_version)
    if cursor is not None:
        try:
            position = PagePosition.model_validate_json(
                base64.b64decode(cursor, altchars=b"-_", validate=True)
            )
            if (position.platform, position.doc_type, position.active_version) != (
                platform,
                doc_type,
                active_version,
            ):
                raise ValueError
        except (ValueError, binascii.Error) as exc:
            raise ServiceError(422, "invalid_cursor", "Use a cursor from the same query.") from exc
        query = query.where(
            tuple_(Document.created_at, Document.id) > (position.created_at, position.id)
        )
    rows = (
        await db.execute(query.order_by(Document.created_at, Document.id).limit(limit + 1))
    ).all()
    items = [
        DocumentSummary(
            document_id=doc.id,
            platform=doc.platform,
            doc_type=doc.doc_type,
            created_at=doc.created_at,
            active_version=_revision(row, job),
        )
        for doc, row, job in rows[:limit]
    ]
    next_cursor = None
    if len(rows) > limit:
        last = items[-1]
        position = PagePosition(
            created_at=last.created_at,
            id=last.document_id,
            platform=platform,
            doc_type=doc_type,
            active_version=active_version,
        )
        next_cursor = base64.urlsafe_b64encode(position.model_dump_json().encode()).decode()
    return DocumentPage(items=items, next_cursor=next_cursor)


async def retire(db: AsyncSession, document_id: UUID) -> None:
    async with db.begin():
        doc = await db.get(Document, document_id, with_for_update=True)
        if not doc or doc.deleted_at:
            raise ServiceError(404, "document_not_found", "Document not found.")
        doc.deleted_at = datetime.now(UTC)
        await db.execute(
            update(DocumentVersion)
            .where(DocumentVersion.document_id == doc.id, DocumentVersion.is_active)
            .values(is_active=False)
        )


async def job_status(db: AsyncSession, job_id: UUID) -> JobStatus:
    result = (
        await db.execute(select(Job, DocumentVersion).join(DocumentVersion).where(Job.id == job_id))
    ).one_or_none()
    if result is None:
        raise ServiceError(404, "job_not_found", "Job not found.")
    job, revision = result
    return JobStatus(
        job_id=job.id,
        document_id=revision.document_id,
        document_version_id=revision.id,
        state=job.state,
        progress=job.progress,
        attempts=job.attempts,
        created_at=job.created_at,
        result=JobResult(chunk_count=revision.chunk_count) if job.state == "succeeded" else None,
        error=job.error,
    )
