"""Application settings, loaded from environment variables (and the project-root .env file).

Every tunable value lives here so no other module reads os.environ directly.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

# backend/app/core/config.py -> parents[3] is the project root (RAGBench/).
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # .env also holds values meant for docker-compose
    )

    app_name: str = "RAGBench"
    app_env: str = "development"
    log_level: str = "INFO"

    # Kept as a plain comma-separated string because pydantic-settings would
    # otherwise expect JSON for list fields.
    cors_origins: str = "http://localhost:5173"
    max_upload_mb: int = Field(default=25, gt=0)

    # Uploaded PDFs are stored here as <sha256>.pdf; the user's filename is never used as a path.
    documents_dir: Path = PROJECT_ROOT / "data" / "documents"
    # Dataset JSON files shipped with the project (read-only; used by the sample project).
    datasets_dir: Path = PROJECT_ROOT / "data" / "datasets"
    # Chunking applied at upload time. More chunkings can be added per document later.
    default_chunk_size: int = 400
    default_chunk_overlap: int = 80

    # FAISS index files (one per chunk set and embedding model).
    vector_store_dir: Path = PROJECT_ROOT / "vector_store"
    model_device: str = "cpu"
    embedding_batch_size: int = Field(default=32, gt=0)
    default_reranker_model: str = "ms-marco-MiniLM-L6-v2"

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "ragbench"
    postgres_password: SecretStr = SecretStr("")
    postgres_db: str = "ragbench"
    postgres_test_db: str = "ragbench_test"
    db_connect_timeout_seconds: int = 5

    groq_api_key: SecretStr = SecretStr("")
    groq_model: str = ""
    # Only for models that support it (e.g. openai/gpt-oss-*): low | medium | high. Empty = not sent.
    groq_reasoning_effort: str = ""
    groq_timeout_seconds: float = 30.0
    groq_max_retries: int = Field(default=3, ge=0)
    # Longer waits (e.g. daily quota exhausted) fail fast instead of blocking the request.
    groq_max_retry_wait_seconds: float = 30.0
    default_prompt_version: str = "v2"
    # LLM judge: a different (larger) model than the generator, to reduce self-preference
    # bias; on Groq each model also has its own rate-limit quota.
    judge_model: str = "openai/gpt-oss-120b"
    judge_reasoning_effort: str = "low"
    judge_prompt_version: str = "v1"
    judge_max_completion_tokens: int = 2048
    llm_temperature: float = 0.0
    llm_max_completion_tokens: int = 1024
    # Context budget: ~4 characters per token, so 12,000 chars is about 3,000 tokens.
    llm_max_context_chars: int = 12_000

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def database_url(self, database: str | None = None) -> URL:
        """Build the SQLAlchemy URL. URL.create escapes special characters in the password."""
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=database or self.postgres_db,
        )


@lru_cache
def get_settings() -> Settings:
    """Cached so the .env file is parsed once per process."""
    return Settings()
