"""Label-aware anomaly metrics isolated from operational inference code."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class AnomalyGroundTruth(BaseModel):
    """Evaluation-only label and timing for one window."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    is_anomaly: bool
    event_timestamp: int | None = None


class AnomalyPrediction(BaseModel):
    """A label-free anomaly prediction shared by experiment groups."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    score: float
    detected: bool
    detected_at: int | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)


class AnomalyMetrics(BaseModel):
    """Window classification, ranking, coverage, timing, and latency metrics."""

    model_config = ConfigDict(extra="forbid")

    window_count: int
    anomaly_count: int
    normal_count: int
    prediction_count: int
    coverage: float
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    specificity: float
    false_positive_rate: float
    roc_auc: float | None
    average_precision: float | None
    mean_detection_delay_seconds: float | None
    p95_detection_delay_seconds: float | None
    mean_latency_ms: float | None
    tn: int
    fp: int
    fn: int
    tp: int


def load_tgsphere_ground_truth(
    split_manifest_path: str | Path,
    *,
    split: str = "test",
) -> list[AnomalyGroundTruth]:
    """Read labels only inside this offline evaluation boundary."""

    raw = json.loads(Path(split_manifest_path).read_text(encoding="utf-8"))
    records = raw.get("records") if isinstance(raw, dict) else None
    if not isinstance(records, list):
        raise ValueError("TGSphere split manifest requires a records list")
    values: list[AnomalyGroundTruth] = []
    for row in records:
        if not isinstance(row, dict) or row.get("split") != split:
            continue
        label = int(row["label"])
        if label not in {0, 1}:
            raise ValueError(f"invalid anomaly label: {label}")
        sample_id = str(row["sample_id"])
        event_timestamp = (
            int(sample_id.rsplit("-", 1)[-1]) if label == 1 else None
        )
        values.append(
            AnomalyGroundTruth(
                sample_id=sample_id,
                is_anomaly=bool(label),
                event_timestamp=event_timestamp,
            )
        )
    _index_unique(values, "ground truth")
    return values


def load_anomaly_prediction_jsonl(path: str | Path) -> list[AnomalyPrediction]:
    values: list[AnomalyPrediction] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                values.append(
                    AnomalyPrediction(
                        sample_id=raw["sample_id"],
                        score=raw["score"],
                        detected=raw["detected"],
                        detected_at=raw.get("window_end"),
                        latency_ms=raw.get("runtime_ms"),
                    )
                )
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"invalid anomaly prediction JSONL line {line_number}: {exc}"
                ) from exc
    _index_unique(values, "predictions")
    return values


def evaluate_anomaly(
    ground_truth: list[AnomalyGroundTruth],
    predictions: list[AnomalyPrediction],
) -> AnomalyMetrics:
    """Evaluate all windows; missing predictions count as negative decisions."""

    truth_by_id = _index_unique(ground_truth, "ground truth")
    prediction_by_id = _index_unique(predictions, "predictions")
    unknown = set(prediction_by_id) - set(truth_by_id)
    if unknown:
        raise ValueError(f"predictions contain unknown sample IDs: {sorted(unknown)}")
    if not truth_by_id:
        raise ValueError("ground truth is empty")

    tn = fp = fn = tp = 0
    ranking_pairs: list[tuple[float, bool]] = []
    delays: list[float] = []
    latencies: list[float] = []
    for sample_id, truth in truth_by_id.items():
        prediction = prediction_by_id.get(sample_id)
        detected = prediction.detected if prediction is not None else False
        if truth.is_anomaly and detected:
            tp += 1
        elif truth.is_anomaly:
            fn += 1
        elif detected:
            fp += 1
        else:
            tn += 1
        if prediction is None:
            continue
        ranking_pairs.append((prediction.score, truth.is_anomaly))
        if prediction.latency_ms is not None:
            latencies.append(prediction.latency_ms)
        if (
            truth.is_anomaly
            and detected
            and truth.event_timestamp is not None
            and prediction.detected_at is not None
        ):
            delays.append(max(0.0, prediction.detected_at - truth.event_timestamp))

    count = len(truth_by_id)
    anomaly_count = tp + fn
    normal_count = tn + fp
    precision = _divide(tp, tp + fp)
    recall = _divide(tp, anomaly_count)
    sorted_delays = sorted(delays)
    return AnomalyMetrics(
        window_count=count,
        anomaly_count=anomaly_count,
        normal_count=normal_count,
        prediction_count=len(prediction_by_id),
        coverage=len(prediction_by_id) / count,
        accuracy=(tp + tn) / count,
        precision=precision,
        recall=recall,
        f1_score=_divide(2 * precision * recall, precision + recall),
        specificity=_divide(tn, normal_count),
        false_positive_rate=_divide(fp, normal_count),
        roc_auc=_roc_auc(ranking_pairs),
        average_precision=_average_precision(ranking_pairs),
        mean_detection_delay_seconds=(
            sum(sorted_delays) / len(sorted_delays) if sorted_delays else None
        ),
        p95_detection_delay_seconds=(
            _nearest_rank_percentile(sorted_delays, 0.95) if sorted_delays else None
        ),
        mean_latency_ms=sum(latencies) / len(latencies) if latencies else None,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )


def _roc_auc(values: list[tuple[float, bool]]) -> float | None:
    positives = [score for score, label in values if label]
    negatives = [score for score, label in values if not label]
    if not positives or not negatives:
        return None
    wins = sum(
        1.0 if positive > negative else 0.5 if positive == negative else 0.0
        for positive in positives
        for negative in negatives
    )
    return wins / (len(positives) * len(negatives))


def _average_precision(values: list[tuple[float, bool]]) -> float | None:
    positive_count = sum(label for _, label in values)
    if positive_count == 0:
        return None
    ordered = sorted(values, key=lambda item: item[0], reverse=True)
    hits = 0
    precision_sum = 0.0
    for rank, (_, label) in enumerate(ordered, start=1):
        if label:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / positive_count


def _nearest_rank_percentile(values: list[float], percentile: float) -> float:
    index = max(0, min(len(values) - 1, int(percentile * len(values) + 0.999999) - 1))
    return values[index]


def _divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _index_unique(values: list[BaseModel], label: str) -> dict[str, BaseModel]:
    indexed: dict[str, BaseModel] = {}
    for value in values:
        sample_id = value.sample_id
        if sample_id in indexed:
            raise ValueError(f"duplicate {label} sample ID: {sample_id}")
        indexed[sample_id] = value
    return indexed
