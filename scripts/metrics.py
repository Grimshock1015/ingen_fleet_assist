"""Binary relevance metrics. Evaluate each ranked list before averaging across questions."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean
from uuid import UUID


@dataclass(frozen=True)
class Scores:
    recall_at_5: float
    mrr_at_10: float
    ndcg_at_10: float


def score(expected: Sequence[UUID], ranked: Sequence[UUID]) -> Scores:
    relevant = set(expected)
    if not relevant:
        raise ValueError("Unanswerable questions have no retrieval denominator")
    if len(set(ranked)) != len(ranked):
        raise ValueError("Duplicate result ID")
    hits = [rank for rank, key in enumerate(ranked[:10], 1) if key in relevant]
    dcg = sum(1 / math.log2(rank + 1) for rank in hits)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(10, len(relevant)) + 1))
    return Scores(
        sum(rank <= 5 for rank in hits) / len(relevant), 1 / hits[0] if hits else 0.0, dcg / ideal
    )


def mean_scores(values: Sequence[Scores]) -> Scores:
    return Scores(
        fmean(s.recall_at_5 for s in values),
        fmean(s.mrr_at_10 for s in values),
        fmean(s.ndcg_at_10 for s in values),
    )


def percentile(values: Sequence[float], fraction: float) -> float:
    """Nearest rank, including for small platform subsets."""
    if not values or not 0 < fraction <= 1:
        raise ValueError("Provide observations and a quantile in (0,1]")
    return sorted(values)[math.ceil(len(values) * fraction) - 1]
