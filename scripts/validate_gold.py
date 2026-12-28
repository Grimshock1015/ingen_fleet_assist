"""Validate a private JSONL evaluation set against current PostgreSQL sources."""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import Settings
from app.db.models import active_chunks
from app.models.document import Platform
from app.services.retrieval.ranking import CODE

Split = Literal["dev", "test"]


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(min_length=1)
    question: str = Field(min_length=1, max_length=1000)
    platform: Platform
    split: Split
    answerable: bool
    question_type: Literal["procedure", "specification", "safety", "fault_code"]
    expected_chunk_ids: list[UUID]
    reason: str | None = None


@dataclass(frozen=True)
class Source:
    document_id: UUID
    platform: str
    text: str
    heading: str


def validate(questions: list[Question], sources: dict[UUID, Source]) -> None:
    ids: set[str] = set()
    prompts: set[str] = set()
    assignments: dict[UUID, Split] = {}
    for item in questions:

        def reject(message: str, item_id: str = item.id) -> None:
            raise ValueError(f"{item_id}: {message}")

        if item.id in ids or item.question.casefold() in prompts:
            reject("duplicate ID or question")
        ids.add(item.id)
        prompts.add(item.question.casefold())
        labels = item.expected_chunk_ids
        if len(labels) != len(set(labels)) or bool(labels) != item.answerable:
            reject("inconsistent target IDs")
        if not item.answerable and not item.reason:
            reject("missing reason for unanswerable case")
        for key in labels:
            source = sources.get(key)
            if source is None or source.platform != item.platform:
                raise ValueError(f"{item.id}: target is missing, retired or on another platform")
            if assignments.setdefault(source.document_id, item.split) != item.split:
                reject("document appears in both splits")
            if item.question_type == "fault_code":
                codes = {s.upper() for s in CODE.findall(item.question)}
                row = source.text.partition("|")[0].strip().upper()
                if row not in codes:
                    reject("code differs from the labeled row")


async def load_gold(db: AsyncSession, path: Path) -> tuple[list[Question], dict[str, str | int]]:
    raw = await asyncio.to_thread(path.read_bytes)
    questions = [Question.model_validate_json(line) for line in raw.splitlines()]
    counts = Counter((q.split, q.answerable) for q in questions)
    if counts != {("dev", True): 60, ("dev", False): 12, ("test", True): 90, ("test", False): 18}:
        raise ValueError("Expected the v1 split of 60+12 development and 90+18 test cases")
    async with db.begin():
        sources = {
            chunk.id: Source(doc.id, doc.platform, chunk.text, chunk.section_path)
            for chunk, _, doc in (await db.execute(active_chunks()))
        }
    validate(questions, sources)
    snapshot = [
        (str(key), str(s.document_id), s.platform, s.heading, s.text)
        for key, s in sorted(sources.items())
    ]
    fingerprint = hashlib.sha256(json.dumps(snapshot).encode()).hexdigest()
    return questions, {
        "chunks": len(sources),
        "documents": len({s.document_id for s in sources.values()}),
        "gold_sha256": hashlib.sha256(raw).hexdigest(),
        "corpus_sha256": fingerprint,
    }


async def main(path: Path) -> None:
    engine = create_async_engine(Settings().database_url)
    try:
        async with async_sessionmaker(engine)() as db:
            questions, snapshot = await load_gold(db, path)
        print(json.dumps(snapshot, indent=2))
        for split in ("dev", "test"):
            cases = [q for q in questions if q.split == split]
            print(split, len(cases), "questions,", sum(q.answerable for q in cases), "answerable")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path)
    asyncio.run(main(parser.parse_args().gold))
