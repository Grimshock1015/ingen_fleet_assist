import asyncio
import json
from io import StringIO
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

pytestmark = pytest.mark.anyio


async def test_liveness_is_independent(
    client: httpx.AsyncClient, connection: AsyncMock, ollama: Mock
) -> None:
    response = await client.get("/healthz")
    assert response.status_code == 503  # Deliberately wrong to verify the CI failure path.
    assert response.json() == {"status": "ok"}
    assert response.headers["cache-control"] == "no-store"
    connection.scalar.assert_not_awaited()
    ollama.assert_not_called()


async def test_ready_checks_both_sql_operations_and_provider(
    client: httpx.AsyncClient, connection: AsyncMock, ollama: Mock
) -> None:
    response = await client.get("/readyz")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "checks": {"database": "ok", "vector_store": "ok", "llm_provider": "ok"},
        "failed_dependencies": [],
    }
    sql = [str(call.args[0]) for call in connection.scalar.await_args_list]
    assert sql[0] == "SELECT 1"
    assert "::vector <->" in sql[1]
    request = ollama.call_args.args[0]
    assert request.method == "GET"
    assert request.url.path == "/api/tags"


async def test_database_failure_skips_vector_and_redacts_errors(
    client: httpx.AsyncClient, connection: AsyncMock, log_stream: StringIO
) -> None:
    connection.scalar.side_effect = ConnectionError("sensitive connection details")
    response = await client.get("/readyz", headers={"X-Request-ID": "outage-1"})
    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "checks": {"database": "error", "vector_store": "skipped", "llm_provider": "ok"},
        "failed_dependencies": ["database"],
    }
    connection.scalar.assert_awaited_once()
    assert "sensitive connection details" not in response.text + log_stream.getvalue()
    events = [json.loads(line) for line in log_stream.getvalue().splitlines()]
    assert {event["request_id"] for event in events} == {"outage-1"}
    assert events[0]["dependency"] == "database"
    assert events[0]["error_type"] == "ConnectionError"
    assert events[-1]["status"] == 503


@pytest.mark.parametrize("result", [RuntimeError("vector unavailable"), 0.0])
async def test_vector_failure_is_distinct_from_database_failure(
    client: httpx.AsyncClient, connection: AsyncMock, result: Exception | float
) -> None:
    connection.scalar.side_effect = [1, result]
    response = await client.get("/readyz")
    assert response.status_code == 503
    assert response.json()["checks"] == {
        "database": "ok",
        "vector_store": "error",
        "llm_provider": "ok",
    }
    assert response.json()["failed_dependencies"] == ["vector_store"]


@pytest.mark.parametrize(
    "reply", [httpx.Response(502), httpx.Response(200, json={}), httpx.Response(200, text="bad")]
)
async def test_provider_must_respond_with_a_model_list(
    client: httpx.AsyncClient, ollama: Mock, reply: httpx.Response
) -> None:
    ollama.return_value = reply
    response = await client.get("/readyz")
    assert response.status_code == 503
    assert response.json()["failed_dependencies"] == ["llm_provider"]
    assert response.json()["checks"]["llm_provider"] == "error"


async def test_both_outages_are_reported_together(
    client: httpx.AsyncClient, connection: AsyncMock, ollama: Mock
) -> None:
    connection.scalar.side_effect = [None]
    ollama.side_effect = httpx.ReadTimeout("provider unavailable")
    response = await client.get("/readyz")
    assert response.status_code == 503
    assert response.json()["failed_dependencies"] == ["database", "llm_provider"]
    assert response.json()["checks"]["llm_provider"] == "timeout"


async def test_stuck_query_has_a_deadline(client: httpx.AsyncClient, connection: AsyncMock) -> None:
    async def hang(query: object) -> None:
        await asyncio.Event().wait()

    connection.scalar.side_effect = hang
    response = await asyncio.wait_for(client.get("/readyz"), timeout=3)
    assert response.status_code == 503
    assert response.json()["checks"]["database"] == "timeout"
    assert response.json()["checks"]["vector_store"] == "skipped"
