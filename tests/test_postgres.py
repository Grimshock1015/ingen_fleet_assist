"""Exercise the migration and actual transaction boundaries in fresh PostgreSQL schemas."""

import asyncio
import os
from collections.abc import AsyncIterator
from uuid import UUID, uuid4

import httpx
import pytest
from alembic.config import Config
from sqlalchemy import Connection, func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.schema import CreateSchema, DropSchema

from alembic import command
from app.clients.embedder import StubEmbedder
from app.core.config import Settings
from app.db.models import Chunk, DocumentVersion, Job, active_chunks
from app.main import create_app
from app.services.indexing import IndexStatus, check_index, repair_index
from app.workers.embedding import EmbeddingWorker

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(os.getenv("RUN_POSTGRES_TESTS") != "1", reason="Set RUN_POSTGRES_TESTS=1"),
]


def migrate(connection: Connection) -> None:
    config = Config("alembic.ini")
    config.attributes["connection"] = connection
    config.attributes["version_table_schema"] = connection.scalar(text("SELECT current_schema()"))
    command.upgrade(config, "head")
    command.downgrade(config, "base")
    command.upgrade(config, "head")


@pytest.fixture
async def pg() -> AsyncIterator[AsyncEngine]:
    schema = "test_" + uuid4().hex
    engine = create_async_engine(
        Settings().database_url,
        connect_args={"server_settings": {"search_path": f"{schema},public"}},
    )
    try:
        async with engine.begin() as conn:
            await conn.execute(CreateSchema(schema))
            await conn.run_sync(migrate)
        yield engine
    finally:
        async with engine.begin() as conn:
            await conn.execute(DropSchema(schema, cascade=True, if_exists=True))
        await engine.dispose()


@pytest.fixture
async def http(pg: AsyncEngine) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(Settings())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(base_url="http://test", transport=httpx.ASGITransport(app=app)) as client,
    ):
        app.state.sessions = async_sessionmaker(pg, expire_on_commit=False)
        yield client


async def upload(
    http: httpx.AsyncClient,
    body: str = "E-214 old row",
    filename: str = "manual.md",
    version: str = "v1",
    day: int = 1,
    platform: str = "aido_rover",
) -> httpx.Response:
    return await http.post(
        "/v1/documents",
        files={"file": (filename, f"# Drive\n## Codes\n{body}".encode(), "text/markdown")},
        data={
            "platform": platform,
            "doc_type": "manual",
            "version": version,
            "effective_date": f"2026-01-{day:02d}T01:00:00+01:00",
        },
    )


async def test_concurrent_duplicate_and_job(http: httpx.AsyncClient, pg: AsyncEngine) -> None:
    responses = await asyncio.gather(upload(http), upload(http))
    assert sorted(r.status_code for r in responses) == [200, 202]
    assert len({r.json()["job_id"] for r in responses}) == 1
    assert len({r.json()["document_id"] for r in responses}) == 1
    first = next(r for r in responses if r.status_code == 202)
    assert not first.json()["duplicate"]
    status = await http.get(first.headers["location"])
    assert status.status_code == 200
    assert status.json()["state"] == "succeeded" and status.json()["progress"] == 100
    assert status.json()["result"] == {"chunk_count": 1}
    async with pg.connect() as conn:
        for model in (Job, DocumentVersion, Chunk):
            assert await conn.scalar(select(func.count()).select_from(model)) == 1
    other = await upload(http, platform="fari")
    assert other.status_code == 202
    assert other.json()["document_id"] != first.json()["document_id"]


async def test_revisions_and_soft_delete(http: httpx.AsyncClient, pg: AsyncEngine) -> None:
    original = (await upload(http)).json()
    url = "/v1/documents/" + original["document_id"]
    current = await upload(http, "E-214 new row", version="v2", day=2)
    assert current.status_code == 202 and current.json()["document_id"] == original["document_id"]
    assert (await upload(http)).json()["job_id"] == original["job_id"]
    assert (await upload(http, "changed", day=3)).json()["code"] == "version_conflict"
    assert (await upload(http, "older", version="v0")).json()["code"] == "stale_revision"
    history = (await http.get(url)).json()["versions"]
    assert [(r["version"], r["is_active"]) for r in history] == [("v2", True), ("v1", False)]
    assert history[0]["effective_date"] == "2026-01-02T00:00:00Z"
    assert not (await http.get("/v1/documents?active_version=v1")).json()["items"]
    async with async_sessionmaker(pg)() as session:
        passage, revision, doc = (await session.execute(active_chunks())).one()
        assert (passage.text, passage.page, passage.section_path) == (
            "E-214 new row",
            1,
            "Drive > Codes",
        )
        assert revision.version == "v2" and doc.id == UUID(original["document_id"])
    deleted = await http.delete(url)
    assert deleted.status_code == 204 and deleted.content == b""
    assert (await http.delete(url)).status_code == 404
    assert (await http.get(url)).status_code == 404
    assert (await upload(http)).json()["code"] == "document_deleted"
    assert (await http.get("/v1/documents")).json()["items"] == []
    assert (await http.get("/v1/jobs/" + original["job_id"])).status_code == 200
    assert (await http.get("/v1/jobs/" + str(uuid4()))).status_code == 404
    async with pg.connect() as conn:
        assert not (await conn.execute(active_chunks())).all()
        assert await conn.scalar(select(func.count()).select_from(Chunk)) == 2


async def test_rollback_after_retiring_previous(http: httpx.AsyncClient, pg: AsyncEngine) -> None:
    first = (await upload(http)).json()
    async with pg.begin() as conn:
        await conn.execute(text("ALTER TABLE chunks ADD CHECK (text <> 'fail insert')"))
    failure = await upload(http, "fail insert", version="v2", day=2)
    assert failure.status_code == 503
    assert "fail insert" not in failure.text
    metadata = (await http.get("/v1/documents/" + first["document_id"])).json()
    assert len(metadata["versions"]) == 1
    assert metadata["active_version"]["is_active"]
    async with pg.connect() as conn:
        assert (await conn.execute(active_chunks())).one().text == "E-214 old row"


async def test_cursor_filters_and_invalid_cursor(http: httpx.AsyncClient) -> None:
    ids = [(await upload(http, filename=f"d{i}.md")).json()["document_id"] for i in range(3)]
    await upload(http, platform="fari")
    params = {"platform": "aido_rover", "doc_type": "manual", "active_version": "v1", "limit": "2"}
    first = (await http.get("/v1/documents", params=params)).json()
    params["cursor"] = first["next_cursor"]
    second = (await http.get("/v1/documents", params=params)).json()
    assert [d["document_id"] for d in first["items"] + second["items"]] == ids
    assert second["next_cursor"] is None
    params["platform"] = "fari"
    assert (await http.get("/v1/documents", params=params)).status_code == 422
    assert (await http.get("/v1/documents?cursor=garbage")).json()["code"] == "invalid_cursor"


async def test_vector_publication_and_repair(http: httpx.AsyncClient, pg: AsyncEngine) -> None:
    first = (await upload(http)).json()
    second = (await upload(http, "replacement", version="v2", day=2)).json()
    async with pg.begin() as conn:
        listed = (
            await conn.execute(
                text(
                    "SELECT document_version_id, is_active, model, model_version, "
                    "platform, doc_type "
                    "FROM retrieval_index ORDER BY is_active"
                )
            )
        ).all()
        assert [tuple(row) for row in listed] == [
            (UUID(first["document_version_id"]), False, "stub", "1", "aido_rover", "manual"),
            (UUID(second["document_version_id"]), True, "stub", "1", "aido_rover", "manual"),
        ]
        await conn.execute(text("UPDATE chunk_embeddings SET content_hash = 'stale'"))
    worker = EmbeddingWorker(StubEmbedder(), 1)
    async with async_sessionmaker(pg)() as db:
        async with db.begin():
            assert await check_index(db, worker.model) == IndexStatus(1, 1, 0, 1)
        assert await repair_index(db, worker) == 1
        async with db.begin():
            await db.execute(text("DELETE FROM chunk_embeddings WHERE content_hash <> 'stale'"))
            assert await check_index(db, worker.model) == IndexStatus(1, 0, 1, 0)
        assert await repair_index(db, worker) == 1
        assert await repair_index(db, worker) == 0
        assert (await check_index(db, worker.model)).healthy


async def test_failed_encoding_preserves_the_published_revision(
    http: httpx.AsyncClient, pg: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = (await upload(http)).json()
    monkeypatch.setattr(StubEmbedder, "encode", lambda self, texts: [])
    response = await upload(http, "replacement", version="v2", day=2)
    assert response.status_code == 503 and response.json()["code"] == "embedding_unavailable"
    assert (await upload(http)).json()["duplicate"]
    async with pg.connect() as conn:
        current = (
            (
                await conn.execute(
                    text("SELECT document_version_id FROM retrieval_index WHERE is_active")
                )
            )
            .scalars()
            .all()
        )
        assert current == [UUID(first["document_version_id"])]


async def test_search_filters_replacements_and_deletion(http: httpx.AsyncClient) -> None:
    first = (await upload(http, "E-214 old alert")).json()
    current = (await upload(http, "E-241 | new alert", day=2, version="v2")).json()
    await upload(http, "E-214 | other platform", platform="fari")
    request = {"platform": "aido_rover", "query": "alert"}
    response = await http.post("/v1/search", json=request)
    assert response.status_code == 200 and not response.json()["degraded"]
    (row,) = response.json()["results"]
    assert row["document_id"] == first["document_id"]
    assert row["document_version_id"] == current["document_version_id"]
    assert (row["page"], row["section_path"], row["version"]) == (1, "Drive > Codes", "v2")
    assert row["text"] == "E-241 | new alert" and row["score"] > 0
    for change in [
        {"query": "E-214"},
        {"doc_type": "sop"},
        {"document_id": str(uuid4())},
        {"document_version_id": first["document_version_id"]},
    ]:
        assert (await http.post("/v1/search", json=request | change)).json()["results"] == []
    await http.delete("/v1/documents/" + first["document_id"])
    assert (await http.post("/v1/search", json=request)).json()["results"] == []


async def test_keyword_fallback_for_missing_index_and_vector_sql_failure(
    http: httpx.AsyncClient, pg: AsyncEngine
) -> None:
    await upload(http, "SP-07 | Review the camera assignment")
    await upload(http, "SP-007 | Review the missing date", filename="time.md")
    await upload(http, "SP-07 | camera reference for another site", platform="fari")
    request = {"platform": "aido_rover", "query": "camera assignment"}
    async with pg.begin() as conn:
        await conn.execute(text("DELETE FROM chunk_embeddings"))
    partial = (await http.post("/v1/search", json=request)).json()
    assert partial["degraded_reason"] == "incomplete_index"
    assert len(partial["results"]) == 1
    async with pg.begin() as conn:
        await conn.execute(text("ALTER TABLE chunk_embeddings RENAME embedding TO unavailable"))
    for query in ["camera assignment", "What does sp-07 mean?"]:
        response = await http.post("/v1/search", json=request | {"query": query})
        assert response.status_code == 200
        body = response.json()
        assert body["degraded"] and body["degraded_reason"] == "vector_unavailable"
        (hit,) = body["results"]
        assert hit["text"] == "SP-07 | Review the camera assignment"
        assert hit["exact_code_match"] == ("sp-07" in query)


async def test_model_failure_and_top_k(
    http: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    for i in range(3):
        await upload(http, f"map review {i}", filename=f"map{i}.md")
    monkeypatch.setattr(StubEmbedder, "encode", lambda self, texts: [])
    response = await http.post(
        "/v1/search", json={"platform": "aido_rover", "query": "map", "top_k": 2}
    )
    assert response.status_code == 200
    assert response.json()["degraded_reason"] == "embedding_unavailable"
    assert len(response.json()["results"]) == 2
