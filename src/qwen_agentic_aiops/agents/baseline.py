"""Deterministic monitor and RCA baselines."""

from __future__ import annotations

from qwen_agentic_aiops.agents.base import BaseAgent
from qwen_agentic_aiops.models.events import (
    AlertEvent,
    Evidence,
    EvidenceKind,
    IncidentState,
    RCACandidate,
    RCAResult,
    Severity,
)


class ThresholdMonitorAgent(BaseAgent):
    """Create an alert when an observation exceeds a fixed threshold."""

    def __init__(self) -> None:
        super().__init__("threshold-monitor")

    async def process(self, state: IncidentState) -> IncidentState:
        observation = state.observation
        if observation.value <= observation.threshold:
            state.status = "normal"
            return state

        ratio = observation.value / observation.threshold if observation.threshold else float("inf")
        severity = Severity.WARNING
        if ratio >= 1.5:
            severity = Severity.CRITICAL
        elif ratio >= 1.2:
            severity = Severity.HIGH

        evidence = Evidence(
            kind=EvidenceKind.METRIC,
            source="threshold-monitor",
            service=observation.service,
            summary=(
                f"{observation.metric}={observation.value} exceeded "
                f"threshold={observation.threshold}"
            ),
            observed_at=observation.timestamp,
            payload={
                "metric": observation.metric,
                "value": observation.value,
                "threshold": observation.threshold,
                "labels": observation.labels,
            },
        )
        state.evidence.append(evidence)
        state.alert = AlertEvent(
            service=observation.service,
            alert_name=f"high_{observation.metric}",
            severity=severity,
            metric=observation.metric,
            value=observation.value,
            threshold=observation.threshold,
            occurred_at=observation.timestamp,
            evidence_ids=[evidence.evidence_id],
        )
        state.status = "alerted"
        return state


class BaselineRCAAgent(BaseAgent):
    """A reproducible heuristic baseline, not a learned RCA model."""

    _PATTERNS: dict[str, tuple[str, str, list[str]]] = {
        "cpu": (
            "resource_saturation",
            "The alerted service is saturated according to the CPU observation.",
            ["scale_up", "rate_limit"],
        ),
        "memory": (
            "memory_pressure",
            "The alerted service is under memory pressure.",
            ["restart_pod", "heap_dump"],
        ),
        "error": (
            "service_failure",
            "The alerted service is returning an abnormal error rate.",
            ["circuit_breaker", "rollback"],
        ),
        "latency": (
            "latency_degradation",
            "The alerted service has abnormal latency.",
            ["scale_up", "circuit_breaker"],
        ),
    }

    def __init__(self) -> None:
        super().__init__("baseline-rca")

    async def process(self, state: IncidentState) -> IncidentState:
        if state.alert is None:
            return state

        normalized = state.alert.metric.lower()
        cause_type = "unknown_anomaly"
        summary = "The alerted service is the baseline root-cause candidate."
        playbooks = ["restart_pod"]
        for token, values in self._PATTERNS.items():
            if token in normalized:
                cause_type, summary, playbooks = values
                break

        state.primary_rca = RCAResult(
            source="deterministic-baseline",
            model_version="0.1.0",
            candidates=[
                RCACandidate(
                    service=state.alert.service,
                    cause_type=cause_type,
                    summary=summary,
                    score=0.5,
                    evidence_refs=list(state.alert.evidence_ids),
                )
            ],
            suggested_playbooks=playbooks,
        )
        state.status = "rca_completed"
        return state
