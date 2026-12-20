import math
from collections import OrderedDict
from hashlib import sha256
from time import monotonic

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.config import Settings
from app.core.logging import request_id
from app.models.errors import ErrorResponse, ServiceError


def error(
    status: int,
    code: str,
    message: str,
    *,
    details: list[dict[str, str]] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        code=code, message=message, request_id=request_id.get(), details=details or []
    )
    return JSONResponse(body.model_dump(), status_code=status, headers=headers)


def register_errors(app: FastAPI) -> None:
    @app.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError) -> JSONResponse:
        return error(exc.status, exc.code, str(exc))

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Exclude inputs and parser exceptions, which can contain private data.
        return error(
            422,
            "validation_error",
            "Check the required fields and formats.",
            details=[
                {"field": ".".join(map(str, item["loc"])), "reason": item["type"]}
                for item in exc.errors()
            ],
        )

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        code, message = {
            404: ("not_found", "Route not found."),
            405: ("method_not_allowed", "Method not allowed."),
            413: ("upload_too_large", "Request exceeds the size limit."),
        }.get(exc.status_code, ("bad_request", "Cannot read the request."))
        return error(exc.status_code, code, message, headers=dict(exc.headers or {}))


class RequestLimits:
    """Bound each API client's fixed window and cap both known and streamed body sizes."""

    max_clients = 10_000

    def __init__(self, app: ASGIApp, settings: Settings) -> None:
        self.app = app
        self.maximum = settings.requests_per_minute
        self.body_limit = settings.max_upload_bytes + 65536  # multipart boundaries and fields
        self.windows: OrderedDict[bytes, tuple[float, int]] = OrderedDict()

    def retry_after(self, request: Request) -> int:
        supplied = request.headers.get("X-API-Key", "").strip()
        host = request.client.host if request.client else "unknown"
        identity = "key:" + supplied if supplied else "ip:" + host
        key = sha256(identity.encode()).digest()
        now = monotonic()
        while self.windows and next(iter(self.windows.values()))[0] <= now:
            self.windows.popitem(last=False)
        if key not in self.windows and len(self.windows) >= self.max_clients:
            return math.ceil(next(iter(self.windows.values()))[0] - now)
        end, count = self.windows.get(key, (now + 60, 0))
        if count >= self.maximum:
            return math.ceil(end - now)
        self.windows[key] = (end, count + 1)
        return 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith("/v1/"):
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        wait = self.retry_after(request)
        if wait:
            response = error(
                429, "rate_limited", "Try again later.", headers={"Retry-After": str(wait)}
            )
            await response(scope, receive, send)
            return
        length = request.headers.get("content-length", "0")
        if not length.isascii() or not length.isdecimal() or len(length) > 20:
            await error(400, "bad_request", "Invalid content length.")(scope, receive, send)
            return
        if int(length) > self.body_limit:
            await error(413, "upload_too_large", "Request exceeds the size limit.")(
                scope, receive, send
            )
            return
        remaining = self.body_limit

        async def bounded_receive() -> Message:
            nonlocal remaining
            message = await receive()
            remaining -= len(message.get("body", b""))
            if remaining < 0:
                raise HTTPException(413)
            return message

        await self.app(scope, bounded_receive, send)
