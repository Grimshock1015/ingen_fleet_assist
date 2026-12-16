from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from scripts import configure


def test_local_setup_preserves_existing_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    template = (configure.ROOT / ".env.example").read_text(encoding="utf-8")
    assert "POSTGRES_PASSWORD=\n" in template
    (tmp_path / ".env.example").write_text(template, encoding="utf-8")
    monkeypatch.setattr(configure, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)
    configure.main()
    password = Settings().database_url.password
    assert password and password not in repr(Settings())
    configure.main()
    assert Settings().database_url.password == password


def test_environment_overrides_file_and_rejects_invalid_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("PROBE_TIMEOUT_SECONDS=3\n", encoding="utf-8")
    monkeypatch.setenv("PROBE_TIMEOUT_SECONDS", "1.5")
    assert Settings().probe_timeout_seconds == 1.5
    monkeypatch.setenv("PROBE_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValidationError):
        Settings()
