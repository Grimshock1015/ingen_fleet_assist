# Week 1 failure checks

Both checks ran on `codex/verify-week1-checks` on December 16, 2026. The API code and [CI workflow](../.github/workflows/ci.yml) stayed unchanged throughout.

## PostgreSQL outage

A local Uvicorn process served real HTTP requests against PostgreSQL 16 with pgvector and Ollama from Docker Compose. The checkout was [0288d2f](https://github.com/Grimshock1015/ingen_fleet_assist/commit/0288d2f0a5e2d02529d6f292abc1149aa6d3448f). Only a test assertion differed from `main`.

| Time (UTC) | Database container | GET /healthz | GET /readyz | Failed dependencies |
| --- | --- | --- | --- | --- |
| 13:04:03 | Running, healthy | 200 | 200 | None |
| 13:04:06–08 | Exited after `docker compose stop database` | 200 | 503 | `database` |
| 13:04:13 | Healthy after `docker compose up -d --wait database` | 200 | 200 | None |

The same API process handled all six requests. Ollama stayed healthy. The request log for `week1-stopped-readyz` recorded a database `TimeoutError` and a 503 response after 2,020.62 ms. The response correctly marked the dependent vector check as skipped.

```json
{
  "status": "not_ready",
  "checks": {
    "database": "timeout",
    "vector_store": "skipped",
    "llm_provider": "ok"
  },
  "failed_dependencies": ["database"]
}
```

The [local outage drill](operations.md#reproduce-a-database-outage) gives the commands to reproduce this result.

## GitHub Actions

The branch used the existing push workflow. The only change under test was the expected status in `test_liveness_is_independent`.

| Branch push | Expected HTTP status | Actual HTTP status | GitHub Actions result |
| --- | --- | --- | --- |
| [0288d2f](https://github.com/Grimshock1015/ingen_fleet_assist/commit/0288d2f0a5e2d02529d6f292abc1149aa6d3448f) · deliberate failure | 503 | 200 | [Failed at pytest](https://github.com/Grimshock1015/ingen_fleet_assist/actions/runs/49803103590/job/153440089431#step:8:1) · 1 failed, 13 passed |
| [a9721a5](https://github.com/Grimshock1015/ingen_fleet_assist/commit/a9721a56de584084addc24ad6dafa661934da1fe) · assertion restored | 200 | 200 | [Passed](https://github.com/Grimshock1015/ingen_fleet_assist/actions/runs/49803314594) · 14 passed |

On the first push, Ruff, mypy and Gitleaks passed. Pytest reported `assert 200 == 503` and exited with code 1, which failed the quality job and the workflow. Restoring the original assertion returned all tracked files to their baseline contents.
