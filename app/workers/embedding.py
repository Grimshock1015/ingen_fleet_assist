"""Load once per process. Run model calls off the API event loop."""

import asyncio
import logging

import numpy as np

from app.clients.embedder import DIMENSIONS, Embedder, MiniLM, StubEmbedder
from app.core.config import Settings

logger = logging.getLogger(__name__)


class EmbeddingUnavailable(Exception):
    """Dense inference failed. Do not replace missing vectors with stub results."""


class EmbeddingWorker:
    def __init__(self, model: Embedder, batch_size: int) -> None:
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        self.model = model
        self.batch_size = batch_size
        self._lock = asyncio.Lock()

    @classmethod
    async def start(cls, settings: Settings) -> "EmbeddingWorker":
        model: Embedder
        if settings.embedder == "stub":
            model = StubEmbedder()
        else:
            try:
                model = await asyncio.to_thread(MiniLM, settings.embedding_model_dir)
            except Exception as exc:
                raise EmbeddingUnavailable("Cannot load the local MiniLM files.") from exc
        worker = cls(model, settings.embedding_batch_size)
        await worker.embed(["initialization"])
        return worker

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for offset in range(0, len(texts), self.batch_size):
            batch = texts[offset : offset + self.batch_size]
            try:
                async with self._lock:
                    output = await asyncio.to_thread(self.model.encode, batch)
                matrix = np.asarray(output, dtype=np.float32)
                if (
                    matrix.shape != (len(batch), DIMENSIONS)
                    or not np.isfinite(matrix).all()
                    or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4)
                ):
                    raise ValueError("Expected one normalized 384-dimensional vector per input")
            except Exception as exc:
                logger.warning("embedding.failed", extra={"error_type": type(exc).__name__})
                raise EmbeddingUnavailable("Embedding batch failed.") from exc
            vectors.extend(output)
        return vectors
