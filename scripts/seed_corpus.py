"""Import a checksummed local CSV through the API. No HTTP server or model is needed."""

import argparse
import asyncio
import csv
from hashlib import sha256
from pathlib import Path

import httpx

from app.main import app

MEDIA = {".md": "text/markdown", ".html": "text/html", ".pdf": "application/pdf"}


def read_index(index: Path) -> list[tuple[Path, dict[str, str]]]:
    root = index.resolve().parent
    sources = []
    seen: set[Path] = set()
    with index.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            path = (root / row["path"]).resolve()
            if not path.is_relative_to(root) or path.suffix not in MEDIA or path in seen:
                raise ValueError(f"Invalid or repeated corpus path at row {len(seen) + 2}")
            if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Checksum mismatch for {path.name}")
            seen.add(path)
            sources.append((path, row))
    if not sources:
        raise ValueError("No source files in the index")
    return sources


async def seed(sources: list[tuple[Path, dict[str, str]]]) -> None:
    created = duplicates = chunks = 0
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local"
        ) as client,
    ):
        for path, row in sources:
            content = await asyncio.to_thread(path.read_bytes)
            if sha256(content).hexdigest() != row["sha256"]:
                raise ValueError(f"Changed during import: {path.name}")
            upload = await client.post(
                "/v1/documents",
                data={k: row[k] for k in ("platform", "doc_type", "version", "effective_date")},
                files={"file": (path.name, content, MEDIA[path.suffix])},
            )
            if upload.status_code not in (200, 202):
                raise RuntimeError(f"{path.name}: {upload.status_code} {upload.json()['code']}")
            job = await client.get(upload.headers["location"])
            job.raise_for_status()
            if job.json()["state"] != "succeeded":
                raise RuntimeError(f"Check ingestion of {path.name}")
            chunks += job.json()["result"]["chunk_count"]
            if upload.json()["duplicate"]:
                duplicates += 1
            else:
                created += 1
    print(
        f"{created} created, {duplicates} duplicates, {chunks} chunks across {len(sources)} files"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    asyncio.run(seed(read_index(parser.parse_args().index)))
