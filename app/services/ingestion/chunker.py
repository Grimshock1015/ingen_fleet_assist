import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from hashlib import sha256

from app.models.errors import ServiceError

TOKEN_CAP = 180
OVERLAP = 25
MAX_CHUNKS = 5000


@dataclass(frozen=True)
class Block:
    text: str
    page: int = 1
    level: int = 0
    row: bool = False


@dataclass(frozen=True)
class Passage:
    section_path: str
    page: int
    text: str
    token_count: int

    @property
    def content_hash(self) -> str:
        return sha256(self.text.encode()).hexdigest()


def _windows(section: str, page: int, text: str, row: bool = False) -> Iterator[Passage]:
    # Index offsets keep the original punctuation and spacing inside each passage.
    tokens = list(re.finditer(r"\S+", text))
    if row and len(tokens) > TOKEN_CAP:
        raise ServiceError(422, "row_too_long", "A table row exceeds the passage limit.")
    for start in range(0, len(tokens), TOKEN_CAP - OVERLAP):
        window = tokens[start : start + TOKEN_CAP]
        yield Passage(section, page, text[window[0].start() : window[-1].end()], len(window))
        if start + TOKEN_CAP >= len(tokens):
            break


def _sections(blocks: Iterable[Block]) -> Iterator[Passage]:
    headings: dict[int, str] = {}
    path = "Document"
    page = 1
    pending: list[str] = []
    for block in blocks:
        if not block.text.strip():
            continue
        if "\x00" in block.text or len(block.text) > 1_000_000:
            raise ServiceError(422, "invalid_text", "Invalid or oversized text block.")
        if block.level or block.row or page != block.page:
            yield from _windows(path, page, "\n".join(pending))
            pending.clear()
        page = block.page
        if block.level:
            headings = {k: v for k, v in headings.items() if k < block.level}
            headings[block.level] = block.text
            path = " > ".join(headings.values())
            if len(path) > 1024:
                raise ServiceError(422, "invalid_text", "Heading path exceeds 1024 characters.")
        elif block.row:
            yield from _windows(path, page, block.text, row=True)
        else:
            pending.append(block.text)
    yield from _windows(path, page, "\n".join(pending))


def chunk(blocks: Iterable[Block]) -> list[Passage]:
    passages: list[Passage] = []
    for passage in _sections(blocks):
        if len(passages) >= MAX_CHUNKS:
            raise ServiceError(422, "too_many_chunks", "Document exceeds the passage limit.")
        passages.append(passage)
    if not passages:
        raise ServiceError(422, "empty_document", "No extractable body text found.")
    return passages
