from pathlib import Path

import pytest
from pydantic import ValidationError

from qwen_agentic_aiops.config import Settings


def test_reacr_configuration_is_all_or_nothing() -> None:
    with pytest.raises(ValidationError, match="configuration is missing"):
        Settings(reacr_enabled=True, reacr_run_dir=Path("/tmp/run"))


def test_complete_reacr_configuration_is_accepted() -> None:
    settings = Settings(
        agent_mode="hybrid",
        reacr_enabled=True,
        reacr_run_dir=Path("/tmp/results/run"),
        reacr_allowed_root=Path("/tmp/results"),
        reacr_entity_mapping_path=Path("/tmp/mapping.json"),
        reacr_top_k=3,
    )

    assert settings.reacr_enabled is True
    assert settings.reacr_top_k == 3
