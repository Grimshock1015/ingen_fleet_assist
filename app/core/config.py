from pathlib import Path
from typing import Literal

from pydantic import AnyHttpUrl, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    postgres_host: str = "127.0.0.1"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str = "fleet_assist"
    postgres_user: str = "fleet_assist"
    postgres_password: SecretStr | None = None
    ollama_base_url: AnyHttpUrl = AnyHttpUrl("http://127.0.0.1:11434")
    probe_timeout_seconds: float = Field(default=2.0, gt=0, le=30)
    max_upload_bytes: int = Field(default=5 * 1024 * 1024, gt=0)
    requests_per_minute: int = Field(default=120, gt=0)
    embedder: Literal["minilm", "stub"] = "minilm"
    embedding_model_dir: Path = Path("data/minilm")
    embedding_batch_size: int = Field(default=32, ge=1, le=128)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @property
    def database_url(self) -> URL:
        return URL.create(
            "postgresql+asyncpg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value() if self.postgres_password else None,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )
