"""Run the real FastAPI lifespan with in-memory boundaries for SQL and HTTP."""

import logging
from collections.abc import AsyncIterator, Iterator
from io import StringIO
from unittest.mock import AsyncMock, MagicMock, Mock

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from app.core.config import Settings
from app.core.logging import JsonFormatter
from app.main import create_app
from app.services.readiness import ReadinessService


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def offline_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDER", "stub")


@pytest.fixture
def connection() -> AsyncMock:
    connection = AsyncMock(spec=AsyncConnection)
    connection.scalar.side_effect = [1, 1.0]
    return connection


@pytest.fixture
def ollama() -> Mock:
    return Mock(return_value=httpx.Response(200, json={"models": []}))


@pytest.fixture
async def client(
    monkeypatch: pytest.MonkeyPatch, connection: AsyncMock, ollama: Mock
) -> AsyncIterator[httpx.AsyncClient]:
    engine = MagicMock(spec=AsyncEngine)
    engine.connect.return_value.__aenter__.return_value = connection
    monkeypatch.setattr("app.main.create_async_engine", Mock(return_value=engine))
    app = create_app(Settings(probe_timeout_seconds=0.5))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            base_url="http://ollama.test", transport=httpx.MockTransport(ollama)
        ) as provider,
        httpx.AsyncClient(base_url="http://test", transport=httpx.ASGITransport(app=app)) as api,
    ):
        readiness: ReadinessService = app.state.readiness
        readiness.client = provider
        yield api
    engine.dispose.assert_awaited_once()


@pytest.fixture
def log_stream() -> Iterator[StringIO]:
    # Format while the request is still in context, as in production.
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("app")
    previous = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield stream
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)
