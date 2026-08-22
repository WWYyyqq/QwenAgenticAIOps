"""Environment-driven runtime configuration."""

from pathlib import Path
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings shared by the API, orchestrator, and local Qwen client."""

    model_config = SettingsConfigDict(
        env_prefix="AIOPS_",
        env_file=".env",
        extra="ignore",
    )

    agent_mode: Literal["baseline", "shadow", "hybrid", "qwen_only"] = "baseline"
    workflow_engine: Literal["native", "langgraph"] = "langgraph"
    llm_client: Literal["native", "langchain"] = "langchain"
    graph_checkpointing: bool = True

    qwen_base_url: str = "http://[::1]:8002/v1"
    qwen_api_key: str = "local"
    qwen_model: str = "qwen3-14b-local"
    qwen_timeout_seconds: float = 120.0
    qwen_max_retries: int = 2
    qwen_temperature: float = 0.0

    reacr_enabled: bool = False
    reacr_run_dir: Path | None = None
    reacr_allowed_root: Path | None = None
    reacr_entity_mapping_path: Path | None = None
    reacr_top_k: int = 5

    @model_validator(mode="after")
    def validate_reacr_configuration(self) -> "Settings":
        """Require a complete fixed backend configuration when REACR is enabled."""

        if not 1 <= self.reacr_top_k <= 100:
            raise ValueError("reacr_top_k must be between 1 and 100")
        required = {
            "reacr_run_dir": self.reacr_run_dir,
            "reacr_allowed_root": self.reacr_allowed_root,
            "reacr_entity_mapping_path": self.reacr_entity_mapping_path,
        }
        if self.reacr_enabled and any(value is None for value in required.values()):
            missing = ", ".join(name for name, value in required.items() if value is None)
            raise ValueError(f"REACR is enabled but configuration is missing: {missing}")
        return self


settings = Settings()
