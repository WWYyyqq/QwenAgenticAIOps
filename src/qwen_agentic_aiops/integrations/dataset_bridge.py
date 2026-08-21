"""Explicit dataset identity bridge between independent algorithm pipelines."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DatasetBridgeError(ValueError):
    """Raised when algorithm artifacts are not covered by a declared bridge."""


class DatasetBridge(BaseModel):
    """Declare, rather than infer, how two independently processed datasets align."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["dataset-bridge/v1"]
    bridge_id: str = Field(min_length=1)
    tgsphere_dataset: str = Field(min_length=1)
    reacr_dataset: str = Field(min_length=1)
    identity_keys: list[Literal["case_id", "case_timestamp"]] = Field(min_length=2)
    description: str = Field(min_length=1)

    def validate_datasets(self, *, tgsphere_dataset: str, reacr_dataset: str) -> None:
        if tgsphere_dataset != self.tgsphere_dataset:
            raise DatasetBridgeError(
                "TGSphere dataset is outside the declared bridge: "
                f"artifact={tgsphere_dataset!r}, bridge={self.tgsphere_dataset!r}"
            )
        if reacr_dataset != self.reacr_dataset:
            raise DatasetBridgeError(
                "REACR dataset is outside the declared bridge: "
                f"artifact={reacr_dataset!r}, bridge={self.reacr_dataset!r}"
            )
        if self.identity_keys != ["case_id", "case_timestamp"]:
            raise DatasetBridgeError(
                "AIOps-D1 bridge must align exact case_id and case_timestamp pairs"
            )


def load_dataset_bridge(
    path: str | Path,
    *,
    allowed_root: str | Path,
) -> tuple[DatasetBridge, str]:
    root = Path(allowed_root).resolve()
    bridge_path = Path(path).resolve()
    if not bridge_path.is_relative_to(root):
        raise DatasetBridgeError("Dataset bridge escapes the configured root")
    try:
        raw = bridge_path.read_bytes()
        bridge = DatasetBridge.model_validate(json.loads(raw))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise DatasetBridgeError(f"Cannot load dataset bridge: {exc}") from exc
    return bridge, hashlib.sha256(raw).hexdigest()
