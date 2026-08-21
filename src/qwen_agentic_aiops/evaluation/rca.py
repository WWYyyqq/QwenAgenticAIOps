"""Label-aware RCA metrics isolated from all operational inference code."""

from __future__ import annotations

import csv
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class RCAGroundTruth(BaseModel):
    """Evaluation-only positive entities for one case."""

    model_config = ConfigDict(extra="forbid")

    case_id: int
    positive_entities: list[str] = Field(min_length=1)


class RCAPrediction(BaseModel):
    """A label-free exported prediction shared by every experiment group."""

    model_config = ConfigDict(extra="forbid")

    case_id: int
    ranked_entities: list[str] = Field(default_factory=list)
    abstain: bool = False
    latency_ms: float | None = Field(default=None, ge=0.0)


class RCAMetrics(BaseModel):
    """Comparable ranking, coverage, abstention, validity, and latency metrics."""

    model_config = ConfigDict(extra="forbid")

    case_count: int
    prediction_count: int
    coverage: float
    abstain_rate: float
    missing_prediction_rate: float
    hit_rate_at_1: float
    hit_rate_at_3: float
    hit_rate_at_5: float
    mean_reciprocal_rank: float
    invalid_entity_rate: float | None
    mean_latency_ms: float | None


def load_ground_truth_csv(path: str | Path) -> list[RCAGroundTruth]:
    """Read labels only inside the offline evaluation boundary."""

    values: list[RCAGroundTruth] = []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"case_id", "label_nodes"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("ground-truth CSV requires case_id and label_nodes")
        for row in reader:
            positives = [item for item in row["label_nodes"].split(",") if item]
            values.append(
                RCAGroundTruth(case_id=int(row["case_id"]), positive_entities=positives)
            )
    _index_unique(values, "ground truth")
    return values


def load_prediction_jsonl(path: str | Path) -> list[RCAPrediction]:
    """Read one experiment group's label-free JSONL prediction export."""

    values: list[RCAPrediction] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                values.append(RCAPrediction.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"invalid prediction JSONL line {line_number}: {exc}") from exc
    _index_unique(values, "predictions")
    return values


def evaluate_rca(
    ground_truth: list[RCAGroundTruth],
    predictions: list[RCAPrediction],
    *,
    entity_catalog: set[str] | None = None,
) -> RCAMetrics:
    """Evaluate all cases; missing and abstained predictions count as misses."""

    truth_by_case = _index_unique(ground_truth, "ground truth")
    prediction_by_case = _index_unique(predictions, "predictions")
    unknown_cases = set(prediction_by_case) - set(truth_by_case)
    if unknown_cases:
        raise ValueError(f"predictions contain unknown case IDs: {sorted(unknown_cases)}")

    hits = {1: 0, 3: 0, 5: 0}
    reciprocal_rank_sum = 0.0
    abstained = 0
    missing = 0
    predicted_entities: list[str] = []
    latencies: list[float] = []

    for case_id, truth in truth_by_case.items():
        prediction = prediction_by_case.get(case_id)
        if prediction is None:
            missing += 1
            continue
        if prediction.abstain:
            abstained += 1
            continue
        ranking = prediction.ranked_entities
        predicted_entities.extend(ranking)
        if prediction.latency_ms is not None:
            latencies.append(prediction.latency_ms)
        positives = set(truth.positive_entities)
        for k in hits:
            hits[k] += bool(positives & set(ranking[:k]))
        for rank, entity in enumerate(ranking, start=1):
            if entity in positives:
                reciprocal_rank_sum += 1.0 / rank
                break

    case_count = len(truth_by_case)
    if case_count == 0:
        raise ValueError("ground truth is empty")
    invalid_rate = None
    if entity_catalog is not None:
        invalid = sum(entity not in entity_catalog for entity in predicted_entities)
        invalid_rate = invalid / len(predicted_entities) if predicted_entities else 0.0

    return RCAMetrics(
        case_count=case_count,
        prediction_count=len(prediction_by_case),
        coverage=len(prediction_by_case) / case_count,
        abstain_rate=abstained / case_count,
        missing_prediction_rate=missing / case_count,
        hit_rate_at_1=hits[1] / case_count,
        hit_rate_at_3=hits[3] / case_count,
        hit_rate_at_5=hits[5] / case_count,
        mean_reciprocal_rank=reciprocal_rank_sum / case_count,
        invalid_entity_rate=invalid_rate,
        mean_latency_ms=sum(latencies) / len(latencies) if latencies else None,
    )


def _index_unique(values: list[BaseModel], label: str) -> dict[int, BaseModel]:
    indexed: dict[int, BaseModel] = {}
    for value in values:
        case_id = value.case_id
        if case_id in indexed:
            raise ValueError(f"duplicate {label} case ID: {case_id}")
        indexed[case_id] = value
    return indexed
