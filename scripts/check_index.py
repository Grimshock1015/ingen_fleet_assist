"""Compare current source IDs and hashes with pgvector. Use --repair to backfill gaps."""

import argparse
import asyncio
import json
from dataclasses import asdict

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import Settings
from app.services.indexing import check_index, repair_index
from app.workers.embedding import EmbeddingWorker


async def main(repair: bool) -> int:
    settings = Settings()
    worker = await EmbeddingWorker.start(settings)
    engine = create_async_engine(settings.database_url)
    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as db:
            count = await repair_index(db, worker) if repair else 0
            status = await check_index(db, worker.model)
            print(
                json.dumps(
                    dict(
                        model=worker.model.name,
                        version=worker.model.version,
                        repaired=count,
                        **asdict(status),
                    )
                )
            )
            return 0 if status.healthy else 1
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair", action="store_true")
    raise SystemExit(asyncio.run(main(parser.parse_args().repair)))
