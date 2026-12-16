from fastapi import APIRouter, Request, Response, status

from app.models.health import Liveness, Readiness
from app.services.readiness import ReadinessService

router = APIRouter(tags=["Health"])


@router.get("/healthz", summary="Check the API process without contacting dependencies")
async def healthz() -> Liveness:
    return Liveness()


@router.get(
    "/readyz",
    summary="Check PostgreSQL, pgvector and the Ollama provider",
    responses={503: {"model": Readiness, "description": "One or more dependencies failed"}},
)
async def readyz(request: Request, response: Response) -> Readiness:
    service: ReadinessService = request.app.state.readiness
    report = await service.check()
    if report.failed_dependencies:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return report
