import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api.health import router
from app.api.v1.common import RequestLimits, register_errors
from app.api.v1.routes import router as v1
from app.core.config import Settings
from app.core.logging import RequestLogMiddleware, configure_logging
from app.services.readiness import ReadinessService
from app.workers.embedding import EmbeddingUnavailable, EmbeddingWorker


def create_app(settings: Settings) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        # Lazy connections keep /healthz available during dependency outages.
        timeout = settings.probe_timeout_seconds
        engine = create_async_engine(
            settings.database_url,
            pool_pre_ping=True,
            pool_timeout=timeout,
            connect_args={
                "timeout": timeout,
                "command_timeout": 30,
                "server_settings": {"timezone": "UTC"},
            },
        )
        try:
            application.state.sessions = async_sessionmaker(engine, expire_on_commit=False)
            try:
                application.state.embeddings = await EmbeddingWorker.start(settings)
            except EmbeddingUnavailable:
                logging.getLogger(__name__).warning("embedding.unavailable")
                application.state.embeddings = None
            application.state.max_upload_bytes = settings.max_upload_bytes
            async with httpx.AsyncClient(
                base_url=str(settings.ollama_base_url), timeout=timeout, trust_env=False
            ) as client:
                application.state.readiness = ReadinessService(engine, client, timeout)
                yield
        finally:
            await engine.dispose()

    application = FastAPI(
        title="Fleet Assist",
        version="0.3.0",
        lifespan=lifespan,
        form_limits={"max_fields": 4, "max_files": 1, "max_part_size": 1024},
    )
    register_errors(application)
    application.add_middleware(RequestLimits, settings=settings)
    application.add_middleware(RequestLogMiddleware)
    application.include_router(router)
    application.include_router(v1)
    return application


settings = Settings()
configure_logging(settings.log_level)
app = create_app(settings)
