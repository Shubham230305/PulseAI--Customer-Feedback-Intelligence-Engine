"""Application configuration using environment variables with sensible local defaults."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    pulseai_api_host: str = "127.0.0.1"
    pulseai_api_port: int = 8000
    pulseai_api_base_url: str = "http://127.0.0.1:8000"

    pulseai_db_path: str = "data/pulseai.db"
    pulseai_data_dir: str = "data"
    pulseai_reports_dir: str = "reports"
    pulseai_models_dir: str = "models"

    pulseai_sentiment_model: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    pulseai_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    pulseai_max_seq_length: int = 256
    pulseai_batch_size: int = 16

    pulseai_default_topic_method: str = "bertopic"
    pulseai_default_cluster_method: str = "kmeans"
    pulseai_default_n_clusters: int = 6
    pulseai_min_records_for_bertopic: int = 15
    pulseai_random_seed: int = 42

    pulseai_emerging_window_days: int = 14
    pulseai_emerging_min_count: int = 3
    pulseai_emerging_z_threshold: float = 1.5
    pulseai_emerging_pct_threshold: float = 50.0

    def resolve_path(self, raw: str) -> Path:
        p = Path(raw)
        return p if p.is_absolute() else (ROOT_DIR / p)

    @property
    def db_path(self) -> Path:
        return self.resolve_path(self.pulseai_db_path)

    @property
    def data_dir(self) -> Path:
        return self.resolve_path(self.pulseai_data_dir)

    @property
    def reports_dir(self) -> Path:
        return self.resolve_path(self.pulseai_reports_dir)

    @property
    def models_dir(self) -> Path:
        return self.resolve_path(self.pulseai_models_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
