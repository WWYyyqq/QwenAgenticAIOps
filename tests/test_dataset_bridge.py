import json
from pathlib import Path

import pytest

from qwen_agentic_aiops.integrations.dataset_bridge import (
    DatasetBridgeError,
    load_dataset_bridge,
)


def test_dataset_bridge_requires_declared_datasets(tmp_path: Path) -> None:
    path = tmp_path / "bridge.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "dataset-bridge/v1",
                "bridge_id": "test",
                "tgsphere_dataset": "AIOps",
                "reacr_dataset": "D1_raw_chain",
                "identity_keys": ["case_id", "case_timestamp"],
                "description": "test bridge",
            }
        ),
        encoding="utf-8",
    )
    bridge, digest = load_dataset_bridge(path, allowed_root=tmp_path)
    bridge.validate_datasets(tgsphere_dataset="AIOps", reacr_dataset="D1_raw_chain")
    assert len(digest) == 64
    with pytest.raises(DatasetBridgeError, match="outside the declared bridge"):
        bridge.validate_datasets(tgsphere_dataset="wrong", reacr_dataset="D1_raw_chain")
