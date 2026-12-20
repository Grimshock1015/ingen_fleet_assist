from hashlib import sha256
from pathlib import Path

import pytest

from scripts.seed_corpus import read_index


def test_verify_local_index_before_import(tmp_path: Path) -> None:
    source = tmp_path / "a.md"
    source.write_bytes(b"sample")
    index = tmp_path / "index.csv"
    header = "path,sha256\n"
    record = f"a.md,{sha256(source.read_bytes()).hexdigest()}\n"
    index.write_text(header + record)
    assert read_index(index)[0][0] == source.resolve()
    for text in (
        header,
        header + record + record,
        header + "../a.md,digest\n",
        header + "a.md,bad\n",
    ):
        index.write_text(text)
        with pytest.raises(ValueError):
            read_index(index)
