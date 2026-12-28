import math

import pytest

from app.services.retrieval.ranking import Fusion, bm25, exact_rows, fuse, ranked


def test_bm25_length_and_document_frequency() -> None:
    scores = bm25("camera", ["camera", "camera camera", "drive", "drive shaft"])
    assert scores[0] == pytest.approx(math.log(2) * 2.2 / (1 + 1.2 * (0.25 + 0.75 / 1.5)))
    assert ranked(scores, positive=True) == [1, 0]
    assert bm25("map", []) == []
    assert bm25("the", ["the", ""]) == [0.0, 0.0]


def test_reciprocal_rank_uses_one_based_ranks_and_cutoff() -> None:
    result = fuse([[0, 1, 4], [1, 2, 0]], Fusion(candidates=2, constant=5))
    assert result == pytest.approx({0: 1 / 6, 1: 1 / 7 + 1 / 6, 2: 1 / 7})
    assert ranked([0.5, 0.5, -0.5]) == [0, 1, 2]
    with pytest.raises(ValueError):
        Fusion(0, -1)


def test_exact_paths_preserve_width_and_boundaries() -> None:
    rows = [
        "SP-07 | first",
        "SP-007 | second",
        "SP-070 | third",
        "Reference to SP-07",
        "E-214 alarm",
        "E-214B | different",
    ]
    assert exact_rows("What does sp-07 mean?", rows) == {0}
    assert exact_rows("Compare SP-007 with E-214", rows) == {1, 4}
    assert exact_rows("SP-7", rows) == set()
    assert exact_rows("E-214B", rows) == {5}
    assert exact_rows("a_E-214_suffix", rows) is None
    assert exact_rows("drive fault", rows) is None
