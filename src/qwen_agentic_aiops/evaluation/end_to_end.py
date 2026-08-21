"""Offline evaluation for the TGSphere -> REACR -> Qwen Hybrid chain."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from qwen_agentic_aiops.evaluation.anomaly import (
    AnomalyGroundTruth,
    AnomalyMetrics,
    AnomalyPrediction,
    evaluate_anomaly,
)
from qwen_agentic_aiops.evaluation.rca import (
    RCAGroundTruth,
    RCAMetrics,
    RCAPrediction,
    evaluate_rca,
)


class GateStatus(StrEnum):
    NOT_TRIGGERED = "not_triggered"
    TRIGGER_WITHOUT_CASE = "trigger_without_case"
    UNSUPPORTED_RCA_CASE = "unsupported_rca_case"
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


class EndToEndMetrics(BaseModel):
    """Detection metrics plus conditional and pipeline-wide RCA metrics."""

    model_config = ConfigDict(extra="forbid")

    anomaly: AnomalyMetrics
    shared_rca_case_count: int
    triggered_shared_rca_case_count: int
    completed_shared_rca_case_count: int
    false_alarm_incident_count: int
    unsupported_trigger_count: int
    pipeline_rca: RCAMetrics
    conditional_rca: RCAMetrics | None


def load_end_to_end_jsonl(path: str | Path) -> list[EndToEndPrediction]:
    values: list[EndToEndPrediction] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                values.append(EndToEndPrediction.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"invalid end-to-end line {line_number}: {exc}") from exc
    ids = [item.sample_id for item in values]
    if len(set(ids)) != len(ids):
        raise ValueError("end-to-end predictions contain duplicate sample IDs")
    return values


def evaluate_end_to_end(
    anomaly_truth: list[AnomalyGroundTruth],
    rca_truth: list[RCAGroundTruth],
    predictions: list[EndToEndPrediction],
    *,
    entity_catalog: set[str] | None = None,
) -> EndToEndMetrics:
    truth_by_sample = {item.sample_id: item for item in anomaly_truth}
    rca_truth_by_case = {item.case_id: item for item in rca_truth}
    anomaly_predictions = [
        AnomalyPrediction(
            sample_id=item.sample_id,
            score=item.anomaly_score,
            detected=item.anomaly_detected,
            detected_at=item.detected_at,
            latency_ms=item.anomaly_runtime_ms,
        )
        for item in predictions
    ]
    anomaly_metrics = evaluate_anomaly(anomaly_truth, anomaly_predictions)

    shared = [
        item
        for item in predictions
        if item.case_id is not None and item.case_id in rca_truth_by_case
    ]
    shared_truth = [rca_truth_by_case[item.case_id] for item in shared if item.case_id is not None]
    triggered = [item for item in shared if item.anomaly_detected]
    completed = [
        item for item in shared if item.gate_status == GateStatus.RCA_COMPLETED
    ]
    rca_predictions = [
        RCAPrediction(
            case_id=item.case_id,
            ranked_entities=item.ranked_entities,
            abstain=item.rca_abstain,
            latency_ms=item.rca_latency_ms,
        )
        for item in completed
        if item.case_id is not None
    ]
    pipeline_metrics = evaluate_rca(
        shared_truth,
        rca_predictions,
        entity_catalog=entity_catalog,
    )
    conditional_metrics = None
    if triggered:
        triggered_truth = [
            rca_truth_by_case[item.case_id]
            for item in triggered
            if item.case_id is not None
        ]
        conditional_metrics = evaluate_rca(
            triggered_truth,
            rca_predictions,
            entity_catalog=entity_catalog,
        )

    false_alarms = sum(
        item.anomaly_detected and not truth_by_sample[item.sample_id].is_anomaly
        for item in predictions
    )
    unsupported = sum(
        item.gate_status in {GateStatus.TRIGGER_WITHOUT_CASE, GateStatus.UNSUPPORTED_RCA_CASE}
        for item in predictions
    )
    return EndToEndMetrics(
        anomaly=anomaly_metrics,
        shared_rca_case_count=len(shared),
        triggered_shared_rca_case_count=len(triggered),
        completed_shared_rca_case_count=len(completed),
        false_alarm_incident_count=false_alarms,
        unsupported_trigger_count=unsupported,
        pipeline_rca=pipeline_metrics,
        conditional_rca=conditional_metrics,
    )
