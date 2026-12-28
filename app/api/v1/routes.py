from collections.abc import AsyncIterator
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, Request, Response, UploadFile
from pydantic import AwareDatetime, BeforeValidator
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import (
    Answer,
    DocType,
    DocumentDetail,
    DocumentPage,
    JobStatus,
    Platform,
    Question,
    Receipt,
    Version,
)
from app.models.errors import ErrorResponse, ServiceError
from app.models.search import SearchRequest, SearchResponse
from app.services import documents
from app.services.retrieval.search import search

errors: dict[int | str, dict[str, Any]] = {
    status: {"model": ErrorResponse, "description": description}
    for status, description in {
        400: "Malformed request",
        413: "Request too large",
        422: "Invalid parameters or file",
        429: "Request limit reached. Retry-After gives seconds to wait.",
        503: "Storage unavailable",
    }.items()
}
router = APIRouter(prefix="/v1", responses=errors)
missing = {"model": ErrorResponse, "description": "Record not found"}


async def database(request: Request) -> AsyncIterator[AsyncSession]:
    try:
        async with request.app.state.sessions() as session:
            yield session
    except (SQLAlchemyError, OSError) as exc:
        raise ServiceError(503, "storage_unavailable", "Document storage unavailable.") from exc


Database = Annotated[AsyncSession, Depends(database)]


def require_timestamp(value: object) -> str:
    # Pydantic also accepts strings of Unix seconds, which have no explicit zone.
    if not isinstance(value, str) or "T" not in value.upper():
        raise ValueError("Supply a timestamp with a time zone.")
    return value


@router.post(
    "/documents",
    status_code=202,
    tags=["Documents"],
    responses={
        200: {"model": Receipt, "description": "Previously ingested content"},
        409: {"model": ErrorResponse, "description": "Revision conflict or retired source"},
        415: {"model": ErrorResponse, "description": "Unsupported file signature or MIME type"},
    },
)
async def upload(
    request: Request,
    response: Response,
    db: Database,
    file: Annotated[UploadFile, File(description="UTF-8 Markdown or HTML, or text PDF")],
    platform: Annotated[Platform, Form()],
    doc_type: Annotated[DocType, Form(description="Lowercase category, e.g. manual or sop")],
    version: Annotated[Version, Form(description="Unique label for this revision")],
    effective_date: Annotated[
        AwareDatetime,
        BeforeValidator(require_timestamp),
        Form(description="Effective timestamp with UTC offset"),
    ],
) -> Receipt:
    """Ingest a manual. Keep the filename stem, platform and type stable across revisions."""
    maximum: int = request.app.state.max_upload_bytes
    data = await file.read(maximum + 1)
    if len(data) > maximum:
        raise ServiceError(413, "upload_too_large", "File exceeds the size limit.")
    receipt = await documents.ingest(
        db,
        worker=request.app.state.embeddings,
        filename=file.filename or "",
        media_type=file.content_type or "",
        data=data,
        platform=platform,
        doc_type=doc_type,
        version=version,
        effective_date=effective_date,
    )
    if receipt.duplicate:
        response.status_code = 200
    response.headers["Location"] = f"/v1/jobs/{receipt.job_id}"
    return receipt


@router.get("/documents", tags=["Documents"])
async def browse(
    db: Database,
    platform: Platform | None = None,
    doc_type: DocType | None = None,
    active_version: Version | None = None,
    cursor: Annotated[str | None, Query(max_length=1024)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> DocumentPage:
    """List current documents in creation order. Reuse the same filters with next_cursor."""
    return await documents.list_documents(db, platform, doc_type, active_version, cursor, limit)


@router.get("/documents/{id}", tags=["Documents"], responses={404: missing})
async def get_document(id: UUID, db: Database) -> DocumentDetail:
    """Return the current revision and complete revision history, newest first."""
    return await documents.detail(db, id)


@router.delete("/documents/{id}", status_code=204, tags=["Documents"], responses={404: missing})
async def delete_document(id: UUID, db: Database) -> None:
    """Retire the document and its chunks from current queries while preserving history."""
    await documents.retire(db, id)


@router.get("/jobs/{id}", tags=["Jobs"], responses={404: missing})
async def get_job(id: UUID, db: Database) -> JobStatus:
    """Read import progress and its result. Ingestion currently completes within the upload."""
    return await documents.job_status(db, id)


@router.post("/search", tags=["Search"])
async def find_chunks(body: SearchRequest, db: Database, request: Request) -> SearchResponse:
    """Rank current passages by platform and optional filters.

    Exact fault codes require matching entries. If dense search fails, keyword and code
    matches remain available with degraded=true. A complete database outage returns 503.
    """
    return await search(db, body, request.app.state.embeddings)


@router.post("/ask", tags=["Answers"])
async def ask(question: Question) -> Answer:
    """Validate the request and return a fixed refusal until grounded answers are enabled."""
    return Answer(
        answer="Grounded answers are not available yet.",
        grounded=False,
        citations=[],
        refusal_reason="retrieval_unavailable",
    )
