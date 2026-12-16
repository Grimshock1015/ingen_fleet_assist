from typing import Literal

from pydantic import BaseModel

ProbeStatus = Literal["ok", "error", "timeout", "skipped"]


class Liveness(BaseModel):
    status: Literal["ok"] = "ok"


class Readiness(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: dict[str, ProbeStatus]
    failed_dependencies: list[str]
