from unittest.mock import Mock
from uuid import uuid4

import pytest

from scripts.evaluate_retrieval import Result, summarize, tune
from scripts.metrics import Scores
from scripts.validate_gold import Question


@pytest.mark.anyio
@pytest.mark.parametrize(("split", "answerable"), [("test", True), ("dev", False)])
async def test_tuning_excludes_holdout_and_refusal_cases(split: str, answerable: bool) -> None:
    case = Question.model_validate(
        {
            "id": "sample",
            "question": "test question",
            "platform": "fari",
            "split": split,
            "answerable": answerable,
            "question_type": "procedure",
            "expected_chunk_ids": [],
        }
    )
    with pytest.raises(ValueError, match="development"):
        await tune(Mock(), Mock(), [case])


def test_code_accuracy_is_first_place_not_recall() -> None:
    label = uuid4()
    observations = [
        Result(
            "one", "fari", "fault_code", "dense", 2, Scores(1, 0.5, 0.63), [label], [uuid4(), label]
        ),
        Result("two", "fari", "fault_code", "dense", 3, Scores(1, 1, 1), [label], [label]),
        Result("three", "fari", "procedure", "dense", 4, Scores(0, 0, 0), [label], []),
    ]
    result = summarize(observations)
    assert (result["code_count"], result["code_top_1"]) == (2, 1)
    assert (result["p50_ms"], result["p95_ms"]) == (3, 4)
