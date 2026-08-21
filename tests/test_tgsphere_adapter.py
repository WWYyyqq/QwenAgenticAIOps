from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from qwen_agentic_aiops.integrations.tgsphere import (
    TGSphereArtifactBackend,
    TGSphereArtifactError,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _artifact(tmp_path: Path, prediction: dict[str, object]) -> Path:
    directory = tmp_path / "artifact"
    directory.mkdir()
    predictions = directory / "predictions.jsonl"
    predictions.write_text(json.dumps(prediction) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": "tgsphere-anomaly-artifact/v1",
        "algorithm": "tgsphere",
        "algorithm_version": "main_TCS_v1",
        "dataset": "AIOps",
        "artifact_scope": "formal_candidate",
        "protocol_version": "tgsphere-p0.1-v3",
        "split_seed": 20260427,
        "random_seed": 42,
        "threshold_source": "training_normal_scores_only",
        "threshold_percentile": 80.0,
        "run_config_sha256": "a" * 64,
        "source_predictions_sha256": "b" * 64,
        "predictions_sha256": _sha256(predictions),
        "checkpoint_sha256": "c" * 64,
        "split_manifest_sha256": "d" * 64,
        "split_records_sha256": "e" * 64,
        "prediction_count": 1,
    }
    (directory / "artifact_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return directory


def test_tgsphere_backend_returns_label_free_prediction(tmp_path: Path) -> None:
    artifact = _artifact(
        tmp_path,
        {
            "sample_id": "AIOps-case-0105-1651721971",
            "score": 0.8,
            "detected": True,
            "window_start": 1651721671,
            "window_end": 1651722270,
            "case_id": 105,
            "case_timestamp": 1651721971,
        },
    )
    backend = TGSphereArtifactBackend(artifact, allowed_root=tmp_path)
    result = backend.predict("AIOps-case-0105-1651721971")
    assert result.detected is True
    assert result.case_id == 105
    assert "label" not in result.model_dump_json()


def test_tgsphere_backend_rejects_label_leakage(tmp_path: Path) -> None:
    artifact = _artifact(
        tmp_path,
        {
            "sample_id": "sample-1",
            "score": 0.2,
            "detected": False,
            "window_start": 1,
            "window_end": 2,
            "case_id": None,
            "case_timestamp": None,
            "label": 0,
        },
    )
    with pytest.raises(TGSphereArtifactError, match="Evaluation label"):
        TGSphereArtifactBackend(artifact, allowed_root=tmp_path)
