"""Run tune, dev and test in order. The final evaluation refuses a repeated test run."""

import argparse
import asyncio
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import Settings
from app.models.search import SearchRequest
from app.services.indexing import check_index
from app.services.ingestion.chunker import OVERLAP, TOKEN_CAP
from app.services.retrieval.ranking import Fusion
from app.services.retrieval.search import DEFAULT_FUSION, Method, search
from app.workers.embedding import EmbeddingWorker
from scripts.metrics import Scores, mean_scores, percentile, score
from scripts.validate_gold import Question, load_gold

METHODS: tuple[Method, ...] = ("bm25", "dense", "hybrid")


@dataclass
class Result:
    id: str
    platform: str
    question_type: str
    method: Method
    milliseconds: float
    metrics: Scores
    expected: list[UUID]
    retrieved: list[UUID]


async def run_query(
    db: AsyncSession, worker: EmbeddingWorker, item: Question, method: Method, config: Fusion
) -> Result:
    request = SearchRequest(query=item.question, platform=item.platform, top_k=10)
    start = perf_counter_ns()
    response = await search(db, request, worker, method, config)
    elapsed = (perf_counter_ns() - start) / 1e6
    if response.degraded:
        raise RuntimeError(f"Degraded result for {item.id}. No fallback scores allowed.")
    ids = [hit.chunk_id for hit in response.results]
    return Result(
        item.id,
        item.platform,
        item.question_type,
        method,
        elapsed,
        score(item.expected_chunk_ids, ids),
        item.expected_chunk_ids,
        ids,
    )


def summarize(records: Sequence[Result]) -> dict[str, Any]:
    times = [r.milliseconds for r in records]
    codes = [r for r in records if r.question_type == "fault_code"]
    return {
        "n": len(records),
        **asdict(mean_scores([r.metrics for r in records])),
        "p50_ms": percentile(times, 0.5),
        "p95_ms": percentile(times, 0.95),
        "code_count": len(codes),
        "code_top_1": sum(bool(r.retrieved) and r.retrieved[0] in r.expected for r in codes),
    }


async def tune(db: AsyncSession, worker: EmbeddingWorker, cases: list[Question]) -> dict[str, Any]:
    if any(item.split != "dev" or not item.answerable for item in cases):
        raise ValueError("Tuning accepts answerable development data only")
    grid = []
    for depth in (20, 40, 60):
        for constant in (5, 20, 60):
            fusion = Fusion(depth, constant)
            scores = [
                (await run_query(db, worker, item, "hybrid", fusion)).metrics for item in cases
            ]
            record = {**asdict(fusion), **asdict(mean_scores(scores))}
            grid.append(record)
            print(json.dumps(record), flush=True)
    # Prefer shallow candidate lists and the conventional constant on an exact tie.
    best = max(
        grid,
        key=lambda row: (
            row["recall_at_5"],
            row["mrr_at_10"],
            row["ndcg_at_10"],
            -row["candidates"],
            row["constant"],
        ),
    )
    return {"grid": grid, "chosen": {k: best[k] for k in ("candidates", "constant")}}


async def measure(
    db: AsyncSession, worker: EmbeddingWorker, cases: list[Question]
) -> dict[str, Any]:
    results = []
    for index, item in enumerate(cases):
        # Rotate methods to avoid giving one baseline the first slot every time.
        offset = index % len(METHODS)
        for method in METHODS[offset:] + METHODS[:offset]:
            results.append(await run_query(db, worker, item, method, DEFAULT_FUSION))
    summary = {}
    for platform in ["all", *sorted({q.platform for q in cases})]:
        subset = [r for r in results if platform == "all" or r.platform == platform]
        summary[platform] = {m: summarize([r for r in subset if r.method == m]) for m in METHODS}
    print(json.dumps(summary["all"], indent=2))
    return {"summary": summary, "records": [asdict(r) for r in results]}


async def evaluate(db: AsyncSession, path: Path, mode: str, output: Path) -> None:
    settings = Settings()
    if settings.embedder != "minilm":
        raise ValueError("The benchmark requires real MiniLM weights.")
    worker = await EmbeddingWorker.start(settings)
    questions, snapshot = await load_gold(db, path)
    async with db.begin():
        status = await check_index(db, worker.model)
    if not status.healthy or status.chunks != snapshot["chunks"]:
        raise RuntimeError("Repair the vector index before evaluating.")
    context = {
        **snapshot,
        "model": worker.model.name,
        "model_version": worker.model.version,
        "token_cap": TOKEN_CAP,
        "overlap": OVERLAP,
        "top_k": 10,
    }
    split = "test" if mode == "test" else "dev"
    cases = [q for q in questions if q.split == split and q.answerable]
    await asyncio.to_thread(output.mkdir, parents=True, exist_ok=True)
    if (output / "test.started").exists() or (output / "test.json").exists():
        raise RuntimeError("Final run already started. Preserve this evaluation directory.")
    if mode != "tune":
        selected = json.loads((output / "tune.json").read_text(encoding="utf-8"))
        if selected["context"] != context or selected["chosen"] != asdict(DEFAULT_FUSION):
            raise RuntimeError(
                "The corpus, model or search defaults differ from the dev selection."
            )
    if mode == "test":
        dev = json.loads((output / "dev.json").read_text(encoding="utf-8"))
        if dev["context"] != context or dev["fusion"] != asdict(DEFAULT_FUSION):
            raise RuntimeError("Freeze settings and complete the dev evaluation first.")
    for method in METHODS:
        # Exclude cold startup, connection establishment and query compilation from timing.
        await search(
            db, SearchRequest(query="startup probe", platform="aido_rover"), worker, method
        )
    if mode == "test":
        with (output / "test.started").open("x", encoding="utf-8") as marker:
            json.dump(context, marker)
    if mode == "tune":
        data = await tune(db, worker, cases)
    else:
        data = {"fusion": asdict(DEFAULT_FUSION), **await measure(db, worker, cases)}
    payload = {"mode": mode, "context": context, **data}
    (output / f"{mode}.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path)
    parser.add_argument("mode", choices=("tune", "dev", "test"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    engine = create_async_engine(Settings().database_url)
    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as db:
            await evaluate(db, args.gold, args.mode, args.output)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
