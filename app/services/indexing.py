"""Index the same heading and passage text for new uploads and existing documents."""

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import and_, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.clients.embedder import Embedder
from app.db.models import Chunk, ChunkEmbedding, active_chunks
from app.workers.embedding import EmbeddingWorker


def passage_text(chunk: Chunk) -> str:
    return f"{chunk.section_path}\n{chunk.text}"


async def embed_chunks(worker: EmbeddingWorker, chunks: Sequence[Chunk]) -> list[ChunkEmbedding]:
    vectors = await worker.embed([passage_text(chunk) for chunk in chunks])
    return [
        ChunkEmbedding(
            chunk_id=chunk.id,
            model=worker.model.name,
            model_version=worker.model.version,
            content_hash=chunk.content_hash,
            embedding=vector,
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]


@dataclass(frozen=True)
class IndexStatus:
    chunks: int
    vectors: int
    missing: int
    stale: int

    @property
    def healthy(self) -> bool:
        return self.missing == self.stale == 0


async def check_index(db: AsyncSession, model: Embedder) -> IndexStatus:
    # Primary and foreign keys prevent duplicate IDs and orphan vectors. Count only
    # active chunks, ignoring retained history and other versions of the model.
    e = ChunkEmbedding
    joined = active_chunks().outerjoin(
        e, and_(e.chunk_id == Chunk.id, e.model == model.name, e.model_version == model.version)
    )
    counts = joined.with_only_columns(
        func.count(Chunk.id),
        func.count(e.chunk_id),
        func.count().filter(e.content_hash != Chunk.content_hash),
    )
    chunks, vectors, stale = (await db.execute(counts)).one()
    return IndexStatus(chunks, vectors, chunks - vectors, stale)


async def repair_index(db: AsyncSession, worker: EmbeddingWorker) -> int:
    """Fill gaps in bounded batches. Retrying after interruption resumes at the next gap."""
    e = ChunkEmbedding
    indexed = (
        select(e.chunk_id)
        .where(
            e.chunk_id == Chunk.id,
            e.model == worker.model.name,
            e.model_version == worker.model.version,
            e.content_hash == Chunk.content_hash,
        )
        .exists()
    )
    pending = (
        active_chunks()
        .with_only_columns(Chunk)
        .where(~indexed)
        .order_by(Chunk.id)
        .limit(worker.batch_size)
    )
    repaired = 0
    while True:
        async with db.begin():
            chunks = (await db.scalars(pending)).all()
            if not chunks:
                return repaired
            rows = await embed_chunks(worker, chunks)
            stmt = insert(e).values(
                [
                    dict(
                        chunk_id=row.chunk_id,
                        model=row.model,
                        model_version=row.model_version,
                        content_hash=row.content_hash,
                        embedding=row.embedding,
                    )
                    for row in rows
                ]
            )
            await db.execute(
                stmt.on_conflict_do_update(
                    index_elements=[e.chunk_id, e.model, e.model_version],
                    set_={
                        "content_hash": stmt.excluded.content_hash,
                        "embedding": stmt.excluded.embedding,
                    },
                )
            )
            repaired += len(rows)
