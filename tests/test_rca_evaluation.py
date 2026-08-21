from pathlib import Path

import pytest

from qwen_agentic_aiops.evaluation.rca import (
    RCAGroundTruth,
    RCAPrediction,
    evaluate_rca,
    load_ground_truth_csv,
)


def test_rca_metrics_count_missing_and_abstained_as_misses() -> None:
    truth = [
        RCAGroundTruth(case_id=1, positive_entities=["a"]),
        RCAGroundTruth(case_id=2, positive_entities=["b", "b-replica"]),
        RCAGroundTruth(case_id=3, positive_entities=["c"]),
    ]
    predictions = [
        RCAPrediction(case_id=1, ranked_entities=["a", "x"], latency_ms=10),
        RCAPrediction(case_id=2, ranked_entities=[], abstain=True, latency_ms=20),
    ]

    metrics = evaluate_rca(truth, predictions, entity_catalog={"a", "b", "c"})

    assert metrics.coverage == pytest.approx(2 / 3)
    assert metrics.abstain_rate == pytest.approx(1 / 3)
    assert metrics.missing_prediction_rate == pytest.approx(1 / 3)
    assert metrics.hit_rate_at_1 == pytest.approx(1 / 3)
    assert metrics.mean_reciprocal_rank == pytest.approx(1 / 3)
    assert metrics.invalid_entity_rate == pytest.approx(0.5)
    assert metrics.mean_latency_ms == 10


def test_ground_truth_loader_is_confined_to_evaluation(tmp_path: Path) -> None:
    path = tmp_path / "eval_predictions.csv"
    path.write_text(
        "case_id,label_nodes,Top1\n1,service-a,service-a:1.0\n",
        encoding="utf-8",
    )

    truth = load_ground_truth_csv(path)

    assert truth == [RCAGroundTruth(case_id=1, positive_entities=["service-a"])]


def test_evaluation_rejects_unknown_cases() -> None:
    truth = [RCAGroundTruth(case_id=1, positive_entities=["a"])]
    predictions = [RCAPrediction(case_id=2, ranked_entities=["a"])]

    with pytest.raises(ValueError, match="unknown case IDs"):
        evaluate_rca(truth, predictions)
