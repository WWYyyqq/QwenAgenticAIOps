"""Normalized telemetry, incident, evidence, and RCA contracts."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""

    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    """Create a readable unique identifier."""

    return f"{prefix}-{uuid4().hex}"


class Severity(StrEnum):
    WARNING = "warning"
    HIGH = "high"
    CRITICAL = "critical"


class EvidenceKind(StrEnum):
    METRIC = "metric"
    LOG = "log"
    TRACE = "trace"
    TOPOLOGY = "topology"
    CHANGE = "change"
    ALGORITHM = "algorithm"


class MetricObservation(BaseModel):
    """A normalized metric observation accepted by a monitor backend."""

    model_config = ConfigDict(extra="forbid")

    service: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    value: float
    threshold: float
    timestamp: datetime = Field(default_factory=utc_now)
    labels: dict[str, str] = Field(default_factory=dict)


class DatasetCaseContext(BaseModel):
    """A label-free reference to one dataset case used by algorithm adapters."""

    model_config = ConfigDict(extra="forbid")

    dataset: str = Field(min_length=1)
    case_id: int
    case_timestamp: int


class Evidence(BaseModel):
    """An immutable, addressable fact available to a decision agent."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(default_factory=lambda: new_id("evidence"))
    kind: EvidenceKind
    source: str
    summary: str
    service: str | None = None
    observed_at: datetime = Field(default_factory=utc_now)
    payload: dict[str, object] = Field(default_factory=dict)


class AlertEvent(BaseModel):
    """A monitor decision based on one or more observations."""

    model_config = ConfigDict(extra="forbid")

    alert_id: str = Field(default_factory=lambda: new_id("alert"))
    service: str
    alert_name: str
    severity: Severity
    metric: str
    value: float
    threshold: float
    occurred_at: datetime = Field(default_factory=utc_now)
    evidence_ids: list[str] = Field(default_factory=list)


class RCACandidate(BaseModel):
    """A ranked root-cause hypothesis."""

    model_config = ConfigDict(extra="forbid")

    service: str
    cause_type: str
    summary: str
    score: float = Field(ge=0.0, le=1.0)
    evidence_refs: list[str] = Field(default_factory=list)


class RCAResult(BaseModel):
    """A versioned RCA result produced by an agent or algorithm tool."""

    model_config = ConfigDict(extra="forbid")

    result_id: str = Field(default_factory=lambda: new_id("rca"))
    source: str
    model_version: str
    candidates: list[RCACandidate] = Field(min_length=1)
    selected_index: int = Field(default=0, ge=0)
    suggested_playbooks: list[str] = Field(default_factory=list)
    abstain: bool = False
    abstain_reason: str | None = None
    created_at: datetime = Field(default_factory=utc_now)

    @property
    def selected(self) -> RCACandidate:
        """Return the selected candidate after validating the index."""

        if self.selected_index >= len(self.candidates):
            raise ValueError("selected_index is outside candidates")
        return self.candidates[self.selected_index]


class AuditRecord(BaseModel):
    """A structured append-only decision trace entry."""

    model_config = ConfigDict(extra="forbid")

    audit_id: str = Field(default_factory=lambda: new_id("audit"))
    actor: str
    action: str
    status: str
    occurred_at: datetime = Field(default_factory=utc_now)
    model: str | None = None
    prompt_version: str | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
    detail: str | None = None
    metadata: dict[str, object] = Field(default_factory=dict)


class IncidentState(BaseModel):
    """The state passed through the agent workflow."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(default_factory=lambda: new_id("incident"))
    status: str = "new"
    observation: MetricObservation
    dataset_context: DatasetCaseContext | None = None
    alert: AlertEvent | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    primary_rca: RCAResult | None = None
    shadow_rca: RCAResult | None = None
    hybrid_rca: RCAResult | None = None
    final_rca: RCAResult | None = None
    decision_trust_score: float | None = Field(default=None, ge=0.0, le=1.0)
    decision_trust_factors: dict[str, float] = Field(default_factory=dict)
    audits: list[AuditRecord] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    def evidence_ids(self) -> set[str]:
        """Return the evidence IDs registered for the incident."""

        return {item.evidence_id for item in self.evidence}
