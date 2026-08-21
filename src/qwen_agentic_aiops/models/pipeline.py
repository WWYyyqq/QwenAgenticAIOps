"""Label-free contracts emitted by the anomaly-gated RCA pipeline."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class GateStatus(StrEnum):
    NOT_TRIGGERED = "not_triggered"
    TRIGGER_WITHOUT_CASE = "trigger_without_case"
    UNSUPPORTED_RCA_CASE = "unsupported_rca_case"
    RCA_READY = "rca_ready"
    RCA_COMPLETED = "rca_completed"
    RCA_ABSTAINED = "rca_abstained"
    RCA_FAILED = "rca_failed"


class EndToEndPrediction(BaseModel):
    """Label-free output of the complete operational replay chain."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    anomaly_score: float
    anomaly_detected: bool
    detected_at: int
    case_id: int | None = None
    case_timestamp: int | None = None
    gate_status: GateStatus
    ranked_entities: list[str] = Field(default_factory=list)
    rca_abstain: bool = False
    anomaly_runtime_ms: float = Field(ge=0.0)
    rca_latency_ms: float | None = Field(default=None, ge=0.0)


def classify_gate(
    *,
    detected: bool,
    case_id: int | None,
    case_timestamp: int | None,
    replay_references: dict[int, int],
) -> GateStatus:
    """Classify the deterministic gate before any RCA or Qwen call occurs."""

    if not detected:
        return GateStatus.NOT_TRIGGERED
    if case_id is None or case_timestamp is None:
        return GateStatus.TRIGGER_WITHOUT_CASE
    expected_timestamp = replay_references.get(case_id)
    if expected_timestamp is None or expected_timestamp != case_timestamp:
        return GateStatus.UNSUPPORTED_RCA_CASE
    return GateStatus.RCA_READY
