# Fleet Assist

[![CI](https://github.com/Grimshock1015/ingen_fleet_assist/actions/workflows/ci.yml/badge.svg)](https://github.com/Grimshock1015/ingen_fleet_assist/actions/workflows/ci.yml)

The Week 1 FastAPI service exposes two operational endpoints. It can report an outage even when it starts with every dependency offline.

| Request | Healthy response | If a dependency fails |
| --- | --- | --- |
| `GET /healthz` | `200 {"status":"ok"}` | Still returns 200 while the process can serve requests |
| `GET /readyz` | 200 after all three checks pass | 503 with the failed names in `failed_dependencies` |

The service uses **Python 3.11** and **uv**. The committed `uv.lock` pins application and development dependencies. The development stack runs PostgreSQL 16 with pgvector and a local Ollama server. No model weights, document corpus or hosted API key are required.

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), Git and Docker with Compose v2. Start Docker, then run these commands from the repository root.

```sh
uv sync --locked
uv run --locked python scripts/configure.py
uv run --locked pre-commit install --install-hooks
docker compose up -d --wait
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The setup script creates a private `.env` with a random database password. Rerunning it preserves existing settings. Keep the same password while reusing the database volume. Only the blank [template](.env.example) belongs in Git.

Open [interactive API docs](http://127.0.0.1:8000/docs) or try both checks in another terminal. Use `curl.exe` on Windows if PowerShell aliases `curl`.

```sh
curl -i http://127.0.0.1:8000/healthz
curl -i -H "X-Request-ID: demo-01" http://127.0.0.1:8000/readyz
```

A healthy readiness response looks like this.

```json
{
  "status": "ready",
  "checks": {"database": "ok", "vector_store": "ok", "llm_provider": "ok"},
  "failed_dependencies": []
}
```

Ollama's model list may be empty. This probe confirms provider connectivity only. To end the session, press Ctrl+C in the API terminal and run `docker compose stop`. See the [operations guide](docs/operations.md) for failure examples, logging and recovery.

## Run the checks

The test suite runs without Docker or a model. To run it from a clean checkout, start with `uv sync --locked`.

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv run --locked pytest --cov=app --cov-report=term-missing
uv run --locked pre-commit run --all-files
```

[CI](.github/workflows/ci.yml) runs lint, formatting, strict type checks, tests and a Gitleaks history scan on every push and pull request. The [pre-commit hooks](.pre-commit-config.yaml) run Ruff, mypy and a staged Gitleaks scan. The first hook installation downloads the Gitleaks build environment.

## Repository layout

| Location | Purpose |
| --- | --- |
| [app/main.py](app/main.py) | App factory, startup and resource cleanup |
| [app/api](app/api) and [app/models](app/models) | HTTP routes and typed response schemas |
| [app/core](app/core) | Pydantic settings, JSON logging and request IDs |
| [app/db](app/db) and [app/services](app/services) | SQL probes, provider check and readiness report |
| [app/workers](app/workers) | Reserved for background job entry points |
| [scripts](scripts) | Development configuration and pgvector initialization |
| [tests](tests) | API, dependency failure, request logging and configuration tests |
| [docs](docs) | Local operations and failure drills |
