import asyncio
import json
import logging
from io import StringIO
from uuid import UUID

import httpx
import pytest

from app.core.logging import request_id


@pytest.mark.anyio
async def test_concurrent_requests_keep_their_own_ids(
    client: httpx.AsyncClient, log_stream: StringIO
) -> None:
    first, second = await asyncio.gather(
        client.get("/readyz", headers={"X-Request-ID": "probe.01"}),
        client.get("/healthz?key=omit-me", headers={"X-Request-ID": "probe.02"}),
    )
    assert first.headers["X-Request-ID"] == "probe.01"
    assert second.headers["X-Request-ID"] == "probe.02"
    logging.getLogger("app").info("outside request")
    events = [json.loads(line) for line in log_stream.getvalue().splitlines()]
    assert events[-1]["request_id"] == "-"
    assert "omit-me" not in log_stream.getvalue()
    assert {event["path"]: event["request_id"] for event in events[:-1]} == {
        "/readyz": "probe.01",
        "/healthz": "probe.02",
    }
    assert all(event["duration_ms"] >= 0 for event in events[:-1])


@pytest.mark.anyio
async def test_missing_or_invalid_ids_are_replaced(
    client: httpx.AsyncClient, log_stream: StringIO
) -> None:
    seen = set()
    for headers in ({}, {"X-Request-ID": "contains spaces"}, {"X-Request-ID": "x" * 65}):
        response = await client.get("/healthz", headers=headers)
        generated = response.headers["X-Request-ID"]
        assert UUID(generated).version == 4
        assert request_id.get() == "-"
        seen.add(generated)
    assert len(seen) == 3
    assert {json.loads(line)["request_id"] for line in log_stream.getvalue().splitlines()} == seen
