from pathlib import Path
from unittest.mock import Mock

import pytest

from app.clients.embedder import StubEmbedder
from app.core.config import Settings
from app.workers.embedding import EmbeddingUnavailable, EmbeddingWorker

pytestmark = pytest.mark.anyio


async def test_warmup_batches_order_and_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    original = StubEmbedder().encode
    mock = Mock(side_effect=original)
    monkeypatch.setattr(StubEmbedder, "encode", mock)
    worker = await EmbeddingWorker.start(Settings(embedder="stub", embedding_batch_size=2))
    assert mock.call_count == 1
    texts = ["a", "b", "a", "left wheel", "wheel"]
    assert await worker.embed(texts) == original(texts)
    assert [len(c.args[0]) for c in mock.call_args_list] == [1, 2, 2, 1]
    assert await worker.embed([]) == []


@pytest.mark.parametrize("bad", [[], [[0.0] * 384], [[float("nan")] * 384], [[1.0]]])
async def test_reject_invalid_vectors(bad: list[list[float]]) -> None:
    model = Mock(spec=StubEmbedder)
    model.encode.return_value = bad
    with pytest.raises(EmbeddingUnavailable):
        await EmbeddingWorker(model, 1).embed(["fault"])


async def test_missing_model_is_not_replaced_with_stub(tmp_path: Path) -> None:
    with pytest.raises(EmbeddingUnavailable):
        await EmbeddingWorker.start(Settings(embedder="minilm", embedding_model_dir=tmp_path))
