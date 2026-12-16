from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import create_async_engine

from app.api.health import router
from app.core.config import Settings
from app.core.logging import RequestLogMiddleware, configure_logging
from app.services.readiness import ReadinessService


def create_app(settings: Settings) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        # Lazy connections keep /healthz available during dependency outages.
        timeout = settings.probe_timeout_seconds
        engine = create_async_engine(
            settings.database_url,
            pool_pre_ping=True,
            pool_timeout=timeout,
            connect_args={"timeout": timeout, "command_timeout": timeout},
        )
        try:
            async with httpx.AsyncClient(
                base_url=str(settings.ollama_base_url), timeout=timeout, trust_env=False
            ) as client:
                application.state.readiness = ReadinessService(engine, client, timeout)
                yield
        finally:
            await engine.dispose()

    application = FastAPI(title="Fleet Assist", version="0.1.0", lifespan=lifespan)
    application.add_middleware(RequestLogMiddleware)
    application.include_router(router)
    return application


settings = Settings()
configure_logging(settings.log_level)
app = create_app(settings)
