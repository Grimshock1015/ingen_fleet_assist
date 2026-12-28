"""Keep lexical and vector candidates in the same PostgreSQL snapshot."""

import logging
import math
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import Select, and_
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chunk, ChunkEmbedding, Document, DocumentVersion, active_chunks
from app.models.search import SearchHit, SearchRequest, SearchResponse
from app.services.indexing import passage_text
from app.services.retrieval.ranking import Fusion, bm25, exact_rows, fuse, ranked
from app.workers.embedding import EmbeddingUnavailable, EmbeddingWorker

Method = Literal["bm25", "dense", "hybrid"]
Reason = Literal["embedding_unavailable", "vector_unavailable", "incomplete_index"]
Source = tuple[Chunk, DocumentVersion, Document]
logger = logging.getLogger(__name__)
DEFAULT_FUSION = Fusion()


def _filtered(request: SearchRequest) -> Select[Source]:
    query = active_chunks().where(Document.platform == request.platform)
    if request.doc_type is not None:
        query = query.where(Document.doc_type == request.doc_type)
    if request.document_id is not None:
        query = query.where(Document.id == request.document_id)
    if request.document_version_id is not None:
        query = query.where(DocumentVersion.id == request.document_version_id)
    return query.order_by(Chunk.id)


@dataclass
class Candidates:
    rows: list[Source]
    cosine: list[float]
    degraded_reason: Reason | None = None


async def _load(
    db: AsyncSession, request: SearchRequest, worker: EmbeddingWorker | None, method: Method
) -> Candidates:
    query = _filtered(request)
    reason: Reason | None = None
    if method != "bm25":
        try:
            if worker is None:
                raise EmbeddingUnavailable
            vector = (await worker.embed([request.query]))[0]
            e = ChunkEmbedding
            distance = e.embedding.cosine_distance(vector)
            # One outer join detects missing or stale vectors without dropping lexical matches.
            combined = query.outerjoin(
                e,
                and_(
                    e.chunk_id == Chunk.id,
                    e.content_hash == Chunk.content_hash,
                    e.model == worker.model.name,
                    e.model_version == worker.model.version,
                ),
            ).add_columns(distance)
            async with db.begin():
                result = (await db.execute(combined)).all()
                rows = [(c, v, d) for c, v, d, _ in result]
                scores = [
                    1.0 - dist
                    for _, _, _, dist in result
                    if dist is not None and math.isfinite(dist)
                ]
                if len(scores) != len(rows):
                    return Candidates(rows, [], "incomplete_index")
                return Candidates(rows, scores)
        except EmbeddingUnavailable:
            reason = "embedding_unavailable"
        except (DBAPIError, OSError):
            # db.begin() has rolled back. If SQL itself is down, the retry propagates to
            # the shared 503 handler instead of returning a misleading empty response.
            reason = "vector_unavailable"
        logger.warning("search.degraded", extra={"dependency": reason})
    async with db.begin():
        return Candidates([(c, v, d) for c, v, d in (await db.execute(query)).all()], [], reason)


def _rank(
    request: SearchRequest, candidates: Candidates, method: Method, fusion: Fusion
) -> list[tuple[int, float, bool]]:
    rows = candidates.rows
    if method == "dense":
        return [(i, candidates.cosine[i], False) for i in ranked(candidates.cosine)]
    lexical = bm25(request.query, [passage_text(chunk) for chunk, _, _ in rows])
    keyword = ranked(lexical, positive=True)
    if method == "bm25":
        return [(i, lexical[i], False) for i in keyword]

    scores = fuse([keyword, ranked(candidates.cosine)], fusion)
    matches = exact_rows(request.query, [chunk.text for chunk, _, _ in rows])
    if matches is not None:
        # Include even a match that fell below both candidate cutoffs. Never substitute a
        # similar code for an unknown one, including when only keyword search is available.
        scores = {i: 1.0 + scores.get(i, 0.0) for i in matches}
    order = sorted(scores, key=lambda i: (-scores[i], i))
    return [(i, scores[i], matches is not None) for i in order]


async def search(
    db: AsyncSession,
    request: SearchRequest,
    worker: EmbeddingWorker | None,
    method: Method = "hybrid",
    fusion: Fusion = DEFAULT_FUSION,
) -> SearchResponse:
    """Only the evaluation harness selects baselines. Public searches always use hybrid."""
    candidates = await _load(db, request, worker, method)
    if method == "dense" and candidates.degraded_reason:
        raise EmbeddingUnavailable("Dense baseline cannot be scored without a complete index.")
    hits = []
    for i, score, exact in _rank(request, candidates, method, fusion)[: request.top_k]:
        chunk, version, doc = candidates.rows[i]
        hits.append(
            SearchHit(
                chunk_id=chunk.id,
                document_id=doc.id,
                document_version_id=version.id,
                platform=request.platform,
                doc_type=doc.doc_type,
                filename=version.filename,
                version=version.version,
                effective_date=version.effective_date,
                section_path=chunk.section_path,
                page=chunk.page,
                text=chunk.text,
                score=score,
                exact_code_match=exact,
            )
        )
    return SearchResponse(
        results=hits,
        degraded=candidates.degraded_reason is not None,
        degraded_reason=candidates.degraded_reason,
    )
