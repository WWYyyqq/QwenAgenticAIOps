from qwen_agentic_aiops.evaluation.anomaly import (
    AnomalyGroundTruth,
    AnomalyPrediction,
    evaluate_anomaly,
)


def test_anomaly_metrics_include_f1_auc_and_delay() -> None:
    truth = [
        AnomalyGroundTruth(sample_id="a", is_anomaly=True, event_timestamp=10),
        AnomalyGroundTruth(sample_id="b", is_anomaly=True, event_timestamp=20),
        AnomalyGroundTruth(sample_id="c", is_anomaly=False),
        AnomalyGroundTruth(sample_id="d", is_anomaly=False),
    ]
    predictions = [
        AnomalyPrediction(sample_id="a", score=0.9, detected=True, detected_at=15),
        AnomalyPrediction(sample_id="b", score=0.2, detected=False, detected_at=25),
        AnomalyPrediction(sample_id="c", score=0.8, detected=True, detected_at=30),
        AnomalyPrediction(sample_id="d", score=0.1, detected=False, detected_at=40),
    ]
    metrics = evaluate_anomaly(truth, predictions)
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.f1_score == 0.5
    assert metrics.roc_auc == 0.75
    assert metrics.mean_detection_delay_seconds == 5.0
    assert (metrics.tn, metrics.fp, metrics.fn, metrics.tp) == (1, 1, 1, 1)
