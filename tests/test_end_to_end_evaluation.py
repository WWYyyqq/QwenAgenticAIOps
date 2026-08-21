from qwen_agentic_aiops.evaluation.anomaly import AnomalyGroundTruth
from qwen_agentic_aiops.evaluation.end_to_end import evaluate_end_to_end
from qwen_agentic_aiops.evaluation.rca import RCAGroundTruth
from qwen_agentic_aiops.models.pipeline import EndToEndPrediction, GateStatus


def test_end_to_end_counts_detection_misses_as_rca_misses() -> None:
    anomaly_truth = [
        AnomalyGroundTruth(sample_id="case-1", is_anomaly=True, event_timestamp=10),
        AnomalyGroundTruth(sample_id="case-2", is_anomaly=True, event_timestamp=20),
        AnomalyGroundTruth(sample_id="normal", is_anomaly=False),
    ]
    rca_truth = [
        RCAGroundTruth(case_id=1, positive_entities=["a"]),
        RCAGroundTruth(case_id=2, positive_entities=["b"]),
    ]
    predictions = [
        EndToEndPrediction(
            sample_id="case-1",
            anomaly_score=0.9,
            anomaly_detected=True,
            detected_at=15,
            case_id=1,
            case_timestamp=10,
            gate_status=GateStatus.RCA_COMPLETED,
            ranked_entities=["a", "b"],
            anomaly_runtime_ms=1,
            rca_latency_ms=2,
        ),
        EndToEndPrediction(
            sample_id="case-2",
            anomaly_score=0.1,
            anomaly_detected=False,
            detected_at=25,
            case_id=2,
            case_timestamp=20,
            gate_status=GateStatus.NOT_TRIGGERED,
            anomaly_runtime_ms=1,
        ),
        EndToEndPrediction(
            sample_id="normal",
            anomaly_score=0.8,
            anomaly_detected=True,
            detected_at=30,
            gate_status=GateStatus.TRIGGER_WITHOUT_CASE,
            anomaly_runtime_ms=1,
        ),
    ]
    metrics = evaluate_end_to_end(anomaly_truth, rca_truth, predictions)
    assert metrics.false_alarm_incident_count == 1
    assert metrics.pipeline_rca.hit_rate_at_1 == 0.5
    assert metrics.conditional_rca is not None
    assert metrics.conditional_rca.hit_rate_at_1 == 1.0
