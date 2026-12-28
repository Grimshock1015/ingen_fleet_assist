"""HTTP boundary checks run without a database, credentials or model weights."""

from collections.abc import AsyncIterator
from unittest.mock import Mock

import httpx
import pytest

from app.core.config import Settings
from app.main import create_app

pytestmark = pytest.mark.anyio

FIELDS = dict(
    platform="aido_rover", doc_type="manual", version="v1", effective_date="2026-01-02T00:00:00Z"
)
ASK = {"platform": "aido_rover", "question": "Where is E-214?"}


@pytest.fixture
async def api() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(Settings(max_upload_bytes=128, requests_per_minute=3))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(base_url="http://test", transport=httpx.ASGITransport(app=app)) as client,
    ):
        app.state.sessions = Mock(side_effect=ConnectionError("private details"))
        yield client


@pytest.mark.parametrize(
    ("name", "mime", "data", "status", "code"),
    [
        ("r.md", "text/markdown", b"x" * 129, 413, "upload_too_large"),
        ("r.md", "text/markdown", b"x" * 70000, 413, "upload_too_large"),
        ("r.md", "image/png", b"sheet", 415, "unsupported_media"),
        ("r.pdf", "application/pdf", b"MZstub", 415, "unsupported_media"),
        ("r.pdf", "application/pdf", b"%PDF-1.5\ncorrupt", 422, "invalid_pdf"),
        ("r.md", "text/markdown", b"   ", 422, "empty_document"),
    ],
)
async def test_upload_rejection(name: str, mime: str, data: bytes, status: int, code: str) -> None:
    # Use a small actual limit for both the stream and file checks.
    app = create_app(Settings(max_upload_bytes=128))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(base_url="http://test", transport=httpx.ASGITransport(app=app)) as http,
    ):
        r = await http.post(
            "/v1/documents",
            data=FIELDS,
            files={"file": (name, data, mime)},
            headers={"X-Request-ID": "reject"},
        )
    assert r.status_code == status
    assert r.json() == {
        "code": code,
        "message": r.json()["message"],
        "details": [],
        "request_id": "reject",
    }
    assert r.headers["X-Request-ID"] == "reject"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("version", None),
        ("platform", None),
        ("doc_type", "../"),
        ("effective_date", "2026-01-01T09:00:00"),
        ("effective_date", "1700000000"),
        ("effective_date", "2099-01-01T00:00:00Z"),
    ],
)
async def test_invalid_fields(client: httpx.AsyncClient, key: str, value: str | None) -> None:
    fields = FIELDS.copy()
    if value is None:
        del fields[key]
    else:
        fields[key] = value
    r = await client.post(
        "/v1/documents", data=fields, files={"file": ("r.md", b"test", "text/markdown")}
    )
    assert r.status_code == 422
    assert r.json()["code"] in {"validation_error", "future_revision"}
    assert r.json()["request_id"] == r.headers["x-request-id"]


async def test_stream_without_length_is_limited(api: httpx.AsyncClient) -> None:
    async def stream() -> AsyncIterator[bytes]:
        for _ in range(7):
            yield b"x" * 10000

    r = await api.post("/v1/ask", content=stream(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and r.json()["code"] == "upload_too_large"


async def test_ask_and_rate_limit_per_key(api: httpx.AsyncClient) -> None:
    for _ in range(3):
        r = await api.post("/v1/ask", headers={"X-API-Key": "first"}, json=ASK)
        assert r.status_code == 200
        assert r.json() == {
            "answer": "Grounded answers are not available yet.",
            "citations": [],
            "grounded": False,
            "refusal_reason": "retrieval_unavailable",
        }
    limited = await api.post("/v1/ask", headers={"X-API-Key": "first"}, json=ASK)
    assert limited.status_code == 429 and limited.json()["code"] == "rate_limited"
    assert 1 <= int(limited.headers["retry-after"]) <= 60
    assert (await api.post("/v1/ask", headers={"X-API-Key": "second"}, json=ASK)).status_code == 200
    assert (await api.get("/healthz")).status_code == 200


async def test_storage_failure_is_redacted(api: httpx.AsyncClient) -> None:
    r = await api.get("/v1/documents")
    assert r.status_code == 503 and r.json()["code"] == "storage_unavailable"
    assert "private details" not in r.text
    search = await api.post("/v1/search", json={"platform": "aido_rover", "query": "fault"})
    assert search.status_code == 503 and search.json()["code"] == "storage_unavailable"


async def test_search_rejects_invalid_filters(client: httpx.AsyncClient) -> None:
    changes: list[dict[str, object]] = [
        {"query": "  "},
        {"top_k": 0},
        {"top_k": 21},
        {"top_k": True},
        {"platform": "all"},
        {"is_active": False},
    ]
    for change in changes:
        response = await client.post(
            "/v1/search", json={"query": "alert", "platform": "aido_rover", **change}
        )
        assert response.status_code == 422
        assert response.json()["code"] == "validation_error"


async def test_rate_limit_expiry_and_capacity(
    api: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.api.v1.common.RequestLimits.max_clients", 1)
    clock = Mock(return_value=50.0)
    monkeypatch.setattr("app.api.v1.common.monotonic", clock)
    assert (await api.post("/v1/ask", json=ASK)).status_code == 200
    clock.return_value = 80.5
    headers = {"X-API-Key": "new-client"}
    denied = await api.post("/v1/ask", headers=headers, json=ASK)
    assert denied.status_code == 429 and denied.headers["retry-after"] == "30"
    clock.return_value = 110.0
    assert (await api.post("/v1/ask", headers=headers, json=ASK)).status_code == 200


async def test_invalid_content_length(api: httpx.AsyncClient) -> None:
    r = await api.post("/v1/ask", headers={"Content-Length": "-1"}, json=ASK)
    assert r.status_code == 400 and r.json()["code"] == "bad_request"


async def test_routes_and_validation(api: httpx.AsyncClient) -> None:
    r = await api.post("/v1/ask", json={"question": "   ", "platform": "secret-input"})
    assert r.status_code == 422 and "secret-input" not in r.text
    assert r.json()["details"][0]["field"].startswith("body.")
    assert (await api.get("/v1/missing")).json()["code"] == "not_found"
    assert (await api.get("/v1/ask")).json()["code"] == "method_not_allowed"
    paths = (await api.get("/openapi.json")).json()["paths"]
    operations = [
        op for path, methods in paths.items() if path.startswith("/v1/") for op in methods.values()
    ]
    assert len(operations) == 7
    assert "post" in paths["/v1/search"]
    for op in operations:
        assert op["description"]
        schema = op["responses"]["422"]["content"]["application/json"]["schema"]
        assert schema["$ref"].endswith("/ErrorResponse")
