# Operating Fleet Assist locally

Use the [startup instructions](../README.md#run-locally) first. The API runs on the host. Compose binds the database and provider to the loopback interface.

## Interpret a readiness result

| Check | What must succeed | Where to look on failure |
| --- | --- | --- |
| `database` | Connect with the configured credentials and return 1 from `SELECT 1` | Check the database container, host port and credentials for this volume. |
| `vector_store` | Compute the pgvector Euclidean distance between two fixed vectors and return 1 | Verify that the `vector` extension is enabled in the configured database. |
| `llm_provider` | Get a successful response from Ollama's `/api/tags` with a `models` array | Check the server address, port and response format. No inference runs here. |

The SQL checks share one connection and deadline. The provider runs concurrently with its own deadline. A check returns `ok`, `error` or `timeout`. If the database fails, the service marks the vector check `skipped` and reports the database as the cause. Independent failures appear together. Raw exception text stays out of the response.

## Reproduce a database outage

Use this drill only with the local development stack. Leave the API running and run the following in another terminal.

```sh
docker compose stop database
curl -i http://127.0.0.1:8000/healthz
curl -i -H "X-Request-ID: db-drill" http://127.0.0.1:8000/readyz
```

Expect 200 for liveness and 503 for readiness. A refused connection can produce `error` in place of `timeout`.

```json
{
  "status": "not_ready",
  "checks": {"database": "timeout", "vector_store": "skipped", "llm_provider": "ok"},
  "failed_dependencies": ["database"]
}
```

Restore the database and verify that readiness returns 200 without restarting the API.

```sh
docker compose up -d --wait database
curl -i http://127.0.0.1:8000/readyz
```

For a provider outage, repeat the drill with `docker compose stop ollama` and `docker compose up -d --wait ollama`. Expect `llm_provider` as the sole failure while the two SQL checks remain healthy.

## Diagnose a vector-only failure

On the default local stack, inspect the extension in the application database.

```sh
docker compose exec database psql -U fleet_assist -d fleet_assist -c "SELECT extversion FROM pg_extension WHERE extname = 'vector';"
```

Compose runs [init.sql](../scripts/init.sql) only when initializing a new database volume. If the query returns no row on an existing development database, enable the extension in that database with an authorized role.

```sh
docker compose exec database psql -U fleet_assist -d fleet_assist -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

## Configuration

Environment variables override `.env`. Restart the API after changing settings.

| Variable | Default | Notes |
| --- | --- | --- |
| `POSTGRES_HOST`, `POSTGRES_PORT` | `127.0.0.1`, `5432` | The port also controls the local Compose binding. |
| `POSTGRES_DB`, `POSTGRES_USER` | `fleet_assist` for both | Used to initialize the development volume. |
| `POSTGRES_PASSWORD` | Generated locally | Required by Compose. Changing the file alone cannot reset an existing database password. |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Use the server root address. |
| `PROBE_TIMEOUT_SECONDS` | `2` | Must be greater than zero and at most 30. |
| `LOG_LEVEL` | `INFO` | Also accepts `DEBUG`, `WARNING` and `ERROR`. |

## Trace a request

Send an `X-Request-ID` consisting of 1–64 ASCII letters, digits, dots, underscores or hyphens. The API replaces absent or invalid IDs with a generated UUID and returns the ID in the response header. Use an opaque identifier and keep private data out of it.

At the default log level, find the matching `request.complete` JSON event on standard output. It records UTC time, method, path, status and elapsed milliseconds. Failed checks add a `dependency.failed` event with the same ID and the exception class. Request bodies and query strings are omitted. Startup and shutdown events use `"-"` because no HTTP request is active.
