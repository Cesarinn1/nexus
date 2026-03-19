"""
Nexus Configuration Module

Centralized configuration management using Pydantic Settings.
All configuration values are loaded from environment variables.
"""

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Application
    app_name: str = "Nexus"
    app_version: str = "1.0.0"
    debug: bool = False

    # Database
    database_url: str = "postgresql://nexus:nexus_secret@localhost:5432/nexus"
    db_pool_size: int = 5
    db_max_overflow: int = 10

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # OpenAI
    openai_api_key: Optional[str] = None
    openai_org_id: Optional[str] = None

    # Anthropic
    anthropic_api_key: Optional[str] = None

    # Hugging Face
    huggingface_token: Optional[str] = None

    # Argos Integration
    argos_api_url: Optional[str] = None
    argos_api_key: Optional[str] = None

    # Security
    secret_key: str = "change-me-in-production"
    api_key_salt: str = "change-me-in-production"
    access_token_expire_minutes: int = 30

    # Storage
    storage_path: str = "./storage"
    max_upload_size_mb: int = 500

    # Rate Limiting
    rate_limit_requests: int = 100
    rate_limit_period: int = 60

    # Training defaults
    default_epochs: int = 3
    default_batch_size: int = 4
    default_learning_rate: float = 2e-5

    # Evaluation
    evaluation_samples: int = 100
    claude_eval_model: str = "claude-3-opus-20240229"

    @property
    def async_database_url(self) -> str:
        """Return async-compatible database URL."""
        return self.database_url.replace("postgresql://", "postgresql+asyncpg://")


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Convenience access
settings = get_settings()
