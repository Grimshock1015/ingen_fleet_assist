from uuid import uuid4

import pytest

from scripts.validate_gold import Question, Source, validate


def test_labels_preserve_platform_source_split_and_code_width() -> None:
    key = uuid4()
    source = Source(uuid4(), "aido_rover", "T-05 | sample", "Appendix")
    record = Question(
        id="a",
        question="T-05?",
        platform="aido_rover",
        split="dev",
        answerable=True,
        question_type="fault_code",
        expected_chunk_ids=[key],
    )
    validate([record], {key: source})
    for invalid in [
        record.model_copy(update={"question": "T-5?"}),
        record.model_copy(update={"expected_chunk_ids": [uuid4()]}),
        record.model_copy(update={"platform": "fari"}),
        record.model_copy(update={"answerable": False}),
    ]:
        with pytest.raises(ValueError):
            validate([invalid], {key: source})
    other = record.model_copy(update={"id": "b", "split": "test", "question": "What is T-05?"})
    with pytest.raises(ValueError, match="both splits"):
        validate([record, other], {key: source})
    with pytest.raises(ValueError, match="duplicate"):
        validate([record, record], {key: source})
