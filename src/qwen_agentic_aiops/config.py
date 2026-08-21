"""Environment-driven runtime configuration."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings shared by the API, orchestrator, and local Qwen client."""

    model_config = SettingsConfigDict(
        env_prefix="AIOPS_",
        env_file=".env",
        extra="ignore",
    )

    agent_mode: Literal["baseline", "shadow", "hybrid"] = "baseline"

    qwen_base_url: str = "http://[::1]:8002/v1"
    qwen_api_key: str = "local"
    qwen_model: str = "qwen3-14b-local"
    qwen_timeout_seconds: float = 120.0
    qwen_max_retries: int = 2
    qwen_temperature: float = 0.0


settings = Settings()
