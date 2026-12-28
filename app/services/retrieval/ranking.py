"""Deterministic rankings. Offsets refer to one filtered, UUID-ordered snapshot."""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

CODE = re.compile(r"(?<![\w-])[a-z]{1,6}-\d+[a-z]?(?![\w-])", re.I)
WORD = re.compile(r"\b\w+(?:-\w+)*\b")
STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "you",
    ]
)


@dataclass(frozen=True)
class Fusion:
    candidates: int = 20
    constant: int = 60

    def __post_init__(self) -> None:
        if self.candidates < 1 or self.constant < 0:
            raise ValueError("Invalid fusion parameters")


def terms(text: str) -> list[str]:
    return [w for w in WORD.findall(text.casefold()) if w not in STOP]


def bm25(query: str, documents: Sequence[str]) -> list[float]:
    """Okapi BM25 with positive Robertson IDF, k1=1.2 and b=0.75."""
    query_terms = sorted(set(terms(query)))
    counts = [Counter(terms(doc)) for doc in documents]
    lengths = [row.total() for row in counts]
    scores = [0.0] * len(counts)
    if not sum(lengths):
        return scores
    average = sum(lengths) / len(lengths)
    for term in query_terms:
        df = sum(term in row for row in counts)
        if not df:
            continue
        idf = math.log1p((len(counts) - df + 0.5) / (df + 0.5))
        for i, row in enumerate(counts):
            if tf := row[term]:
                norm = 1.2 * (0.25 + 0.75 * lengths[i] / average)
                scores[i] += idf * tf * 2.2 / (tf + norm)
    return scores


def ranked(scores: Sequence[float], *, positive: bool = False) -> list[int]:
    return sorted(
        (i for i, score in enumerate(scores) if not positive or score > 0),
        key=lambda i: (-scores[i], i),
    )


def fuse(rankings: Sequence[list[int]], config: Fusion) -> dict[int, float]:
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking[: config.candidates], 1):
            scores[i] += 1 / (config.constant + rank)
    return dict(scores)


def exact_rows(query: str, texts: Sequence[str]) -> set[int] | None:
    """An explicit code restricts results to matching entries. Keep leading zeros."""
    requested = {code.upper() for code in CODE.findall(query)}
    if not requested:
        return None
    matches = set()
    for i, text in enumerate(texts):
        # Recognize Markdown/HTML rows and PDF text lines starting with the code.
        start = text.lstrip(" \t|")
        match = CODE.match(start)
        if match and match[0].upper() in requested:
            matches.add(i)
    return matches
