"""Algorithm boundary models that do not expose internal tensors or labels."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class AlgorithmStatus(StrEnum):
    SUCCESS = "success"
    UNAVAILABLE = "unavailable"
    INVALID_ARTIFACT = "invalid_artifact"
    FAILED = "failed"


class RankedEntity(BaseModel):
    """One native algorithm entity with an optional catalog mapping."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    native_entity: str = Field(min_length=1)
    score: float
    mapped_service: str | None = None


class AlgorithmProvenance(BaseModel):
    """Hashes and configuration needed to reproduce an algorithm result."""

    model_config = ConfigDict(extra="forbid")

    backend: str
    algorithm_version: str
    dataset: str
    artifact_scope: str
    run_config_sha256: str
    predictions_sha256: str
    checkpoint_sha256: str
    entity_mapping_sha256: str | None = None


class RCAAlgorithmResult(BaseModel):
    """A label-free RCA ranking safe to expose to Qwen during inference."""

    model_config = ConfigDict(extra="forbid")

    status: AlgorithmStatus
    algorithm: str
    case_id: int
    case_timestamp: int
    rankings: list[RankedEntity] = Field(min_length=1)
    provenance: AlgorithmProvenance
    runtime_ms: float = Field(ge=0.0)


class AnomalyAlgorithmResult(BaseModel):
    """A label-free anomaly decision safe to expose to the agent workflow."""

    model_config = ConfigDict(extra="forbid")

    status: AlgorithmStatus
    algorithm: str
    sample_id: str = Field(min_length=1)
    score: float
    detected: bool
    window_start: int
    window_end: int
    case_id: int | None = None
    case_timestamp: int | None = None
    provenance: AlgorithmProvenance
    runtime_ms: float = Field(ge=0.0)
