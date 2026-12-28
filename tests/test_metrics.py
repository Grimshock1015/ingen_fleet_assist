import math
from uuid import uuid4

import pytest

from scripts.metrics import Scores, mean_scores, percentile, score


def test_multiple_relevant_chunks_and_cutoffs() -> None:
    rows = [uuid4() for _ in range(11)]
    value = score([rows[1], rows[9], rows[10]], rows)
    assert value.recall_at_5 == pytest.approx(1 / 3)
    assert value.mrr_at_10 == 0.5
    assert value.ndcg_at_10 == pytest.approx(
        (1 / math.log2(3) + 1 / math.log2(11)) / (1 + 1 / math.log2(3) + 0.5)
    )
    assert score([rows[4]], rows).recall_at_5 == 1
    assert score([rows[5]], rows).recall_at_5 == 0
    assert score([rows[10]], rows) == Scores(0, 0, 0)
    assert score([rows[0]], []) == Scores(0, 0, 0)


def test_invalid_judgments_and_macro_average() -> None:
    key = uuid4()
    with pytest.raises(ValueError):
        score([], [key])
    with pytest.raises(ValueError):
        score([key], [key, key])
    assert mean_scores([score([key], [key]), score([key], [])]) == Scores(0.5, 0.5, 0.5)


def test_nearest_rank_percentile() -> None:
    assert percentile([5.0, 3.0, 8.0, 1.0], 0.5) == 3.0
    assert percentile(list(range(1, 101)), 0.95) == 95.0
    with pytest.raises(ValueError):
        percentile([], 0.95)
