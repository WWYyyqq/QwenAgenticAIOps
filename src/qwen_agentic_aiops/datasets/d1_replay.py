"""Validated, label-free D1 case replay manifests.

The runtime intentionally does not import DeepHunt, DGL, Torch, or dataset
ground truth. A separate offline builder converts trusted DeepHunt samples into
this compact JSON contract. Operational agents can then replay observations
without sharing REACR's internal tensors or evaluation labels.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from qwen_agentic_aiops.models.events import (
    DatasetCaseContext,
    Evidence,
    EvidenceKind,
    IncidentState,
    MetricObservation,
)

SCHEMA_VERSION = "d1-replay/v1"
_FORBIDDEN_EVALUATION_FIELDS = {
    "cmdb_id",
    "failure_type",
    "label",
    "label_nodes",
    "positive_entities",
    "root",
}


class D1ReplayError(ValueError):
    """Raised when a replay manifest violates its trust boundary."""


class D1ReplaySource(BaseModel):
    """Content hashes for the three inputs used by the offline builder."""

    model_config = ConfigDict(extra="forbid")

    samples_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    node_hash_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    case_index_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class D1FeatureAnomaly(BaseModel):
    """One entity-level anomaly summary derived from a case window."""

    model_config = ConfigDict(extra="forbid")

    entity: str = Field(min_length=1)
    modality: Literal["metric", "trace", "log"]
    feature_index: int = Field(ge=0)
    anomaly_score: float = Field(ge=0.0)
    window_mean: float
    reference_median: float
    reference_scale: float = Field(gt=0.0)


class D1ReplayCase(BaseModel):
    """A label-free incident boundary and its bounded observation summary."""

    model_config = ConfigDict(extra="forbid")

    case_id: int = Field(ge=0)
    case_timestamp: int = Field(gt=0)
    window_start: int = Field(gt=0)
    window_end: int = Field(gt=0)
    sample_count: int = Field(ge=1)
    anomalies: list[D1FeatureAnomaly] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def validate_case(self) -> D1ReplayCase:
        if not self.window_start <= self.case_timestamp < self.window_end:
            raise ValueError("case timestamp must fall inside the replay window")
        entities = [item.entity for item in self.anomalies]
        if len(set(entities)) != len(entities):
            raise ValueError("replay anomalies must contain unique entities")
        scores = [item.anomaly_score for item in self.anomalies]
        if any(left < right for left, right in zip(scores, scores[1:], strict=False)):
            raise ValueError("replay anomaly scores must be descending")
        return self


class D1ReplayManifest(BaseModel):
    """Versioned output of the trusted offline D1 replay builder."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[SCHEMA_VERSION]
    dataset: str = Field(min_length=1)
    window_seconds: int = Field(ge=60, le=3600)
    reference_cutoff: int = Field(gt=0)
    reference_sample_count: int = Field(ge=1)
    feature_count: int = Field(ge=1)
    entity_count: int = Field(ge=1)
    source: D1ReplaySource
    cases: list[D1ReplayCase] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_manifest(self) -> D1ReplayManifest:
        ids = [item.case_id for item in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("replay manifest contains duplicate case IDs")
        if ids != sorted(ids):
            raise ValueError("replay cases must be sorted by case ID")
        if any(item.case_timestamp < self.reference_cutoff for item in self.cases):
            raise ValueError("replay case precedes the reference cutoff")
        if any(
            anomaly.feature_index >= self.feature_count
            for case in self.cases
            for anomaly in case.anomalies
        ):
            raise ValueError("replay anomaly feature index exceeds feature_count")
        return self


class D1ReplayBackend:
    """Load a fixed replay manifest and construct label-free incident states."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        allowed_root: str | Path,
        expected_dataset: str | None = None,
    ) -> None:
        self.allowed_root = Path(allowed_root).resolve()
        self.manifest_path = Path(manifest_path).resolve()
        if not self.manifest_path.is_relative_to(self.allowed_root):
            raise D1ReplayError("D1 replay manifest escapes the configured root")
        try:
            raw = self.manifest_path.read_bytes()
            value = json.loads(raw)
        except (OSError, json.JSONDecodeError) as exc:
            raise D1ReplayError(f"Cannot read D1 replay manifest: {exc}") from exc
        leaked = _find_forbidden_fields(value)
        if leaked:
            raise D1ReplayError(
                "D1 replay manifest contains evaluation-only fields: "
                + ", ".join(sorted(leaked))
            )
        try:
            self.manifest = D1ReplayManifest.model_validate(value)
        except ValueError as exc:
            raise D1ReplayError(f"Invalid D1 replay manifest: {exc}") from exc
        if expected_dataset is not None and self.manifest.dataset != expected_dataset:
            raise D1ReplayError(
                "D1 replay dataset mismatch: "
                f"expected={expected_dataset!r}, manifest={self.manifest.dataset!r}"
            )
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        self._cases = {item.case_id: item for item in self.manifest.cases}

    @property
    def dataset(self) -> str:
        """Return the dataset identifier shared with the REACR artifact."""

        return self.manifest.dataset

    def case_references(self) -> list[tuple[int, int]]:
        """List replayable case identifiers without exposing labels."""

        return [(item.case_id, item.case_timestamp) for item in self.manifest.cases]

    def incident_state(self, *, case_id: int, case_timestamp: int) -> IncidentState:
        """Create a case-triggered state with data-derived, label-free evidence."""

        try:
            case = self._cases[case_id]
        except KeyError as exc:
            raise D1ReplayError(f"D1 replay case is not present: {case_id}") from exc
        if case.case_timestamp != case_timestamp:
            raise D1ReplayError(
                "D1 replay timestamp mismatch: "
                f"requested={case_timestamp}, manifest={case.case_timestamp}"
            )

        selected = case.anomalies[0]
        observed_at = datetime.fromtimestamp(case.case_timestamp, tz=UTC)
        observation = MetricObservation(
            service=selected.entity,
            metric="d1_case_replay_trigger",
            value=1.0,
            threshold=0.5,
            timestamp=observed_at,
            labels={
                "dataset": self.manifest.dataset,
                "case_id": str(case.case_id),
                "top_modality": selected.modality,
                "top_feature_index": str(selected.feature_index),
                "trigger": "label_free_case_boundary",
            },
        )
        evidence = Evidence(
            kind=EvidenceKind.METRIC,
            source="d1-replay",
            service=selected.entity,
            summary=(
                f"D1 case window contains {len(case.anomalies)} ranked entity-level "
                "multi-modal deviations; this is replay evidence, not a ground-truth root cause"
            ),
            observed_at=observed_at,
            payload={
                "schema_version": self.manifest.schema_version,
                "dataset": self.manifest.dataset,
                "case_id": case.case_id,
                "case_timestamp": case.case_timestamp,
                "window_start": case.window_start,
                "window_end": case.window_end,
                "sample_count": case.sample_count,
                "anomalies": [item.model_dump(mode="json") for item in case.anomalies],
                "source": self.manifest.source.model_dump(mode="json"),
                "manifest_sha256": self.manifest_sha256,
            },
        )
        return IncidentState(
            observation=observation,
            dataset_context=DatasetCaseContext(
                dataset=self.manifest.dataset,
                case_id=case.case_id,
                case_timestamp=case.case_timestamp,
            ),
            evidence=[evidence],
        )


def _find_forbidden_fields(value: object) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key) in _FORBIDDEN_EVALUATION_FIELDS:
                found.add(str(key))
            found.update(_find_forbidden_fields(child))
    elif isinstance(value, list):
        for child in value:
            found.update(_find_forbidden_fields(child))
    return found
