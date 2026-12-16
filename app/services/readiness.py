"""Check independent services in parallel within a bounded request budget."""

import asyncio
import logging

import httpx
from sqlalchemy.ext.asyncio import AsyncEngine

from app.db.probes import check_database, check_vector_store
from app.models.health import ProbeStatus, Readiness

logger = logging.getLogger(__name__)


def _failure(name: str, exc: Exception) -> ProbeStatus:
    # Driver errors can include connection details. Only expose their category.
    logger.warning(
        "dependency.failed", extra={"dependency": name, "error_type": type(exc).__name__}
    )
    if isinstance(exc, TimeoutError | httpx.TimeoutException):
        return "timeout"
    return "error"


class ReadinessService:
    def __init__(self, engine: AsyncEngine, client: httpx.AsyncClient, timeout: float) -> None:
        self.engine = engine
        self.client = client
        self.timeout = timeout

    async def _stores(self) -> dict[str, ProbeStatus]:
        checks: dict[str, ProbeStatus] = {"database": "skipped", "vector_store": "skipped"}
        current = "database"
        try:
            async with asyncio.timeout(self.timeout), self.engine.connect() as connection:
                await check_database(connection)
                checks["database"] = "ok"
                current = "vector_store"
                await check_vector_store(connection)
                checks["vector_store"] = "ok"
        except Exception as exc:
            checks[current] = _failure(current, exc)
        return checks

    async def _provider(self) -> ProbeStatus:
        try:
            async with asyncio.timeout(self.timeout):
                response = await self.client.get("/api/tags")
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
                    raise ValueError("Invalid Ollama model list")
                return "ok"
        except Exception as exc:
            return _failure("llm_provider", exc)

    async def check(self) -> Readiness:
        checks, provider = await asyncio.gather(self._stores(), self._provider())
        checks["llm_provider"] = provider
        failed = [name for name, state in checks.items() if state in {"error", "timeout"}]
        return Readiness(
            status="not_ready" if failed else "ready", checks=checks, failed_dependencies=failed
        )
