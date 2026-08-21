import json
from pathlib import Path

import pytest

from qwen_agentic_aiops.agents.baseline import BaselineRCAAgent, ThresholdMonitorAgent
from qwen_agentic_aiops.core.orchestrator import Orchestrator
from qwen_agentic_aiops.datasets.d1_replay import D1ReplayBackend, D1ReplayError


def _manifest() -> dict:
    return {
        "schema_version": "d1-replay/v1",
        "dataset": "D1_raw_chain",
        "window_seconds": 600,
        "reference_cutoff": 1651721600,
        "reference_sample_count": 100,
        "feature_count": 130,
        "entity_count": 46,
        "source": {
            "samples_sha256": "a" * 64,
            "node_hash_sha256": "b" * 64,
            "case_index_sha256": "c" * 64,
        },
        "cases": [
            {
                "case_id": 105,
                "case_timestamp": 1651721971,
                "window_start": 1651721671,
                "window_end": 1651722271,
                "sample_count": 10,
                "anomalies": [
                    {
                        "entity": "node-1",
                        "modality": "metric",
                        "feature_index": 7,
                        "anomaly_score": 8.2,
                        "window_mean": 1.2,
                        "reference_median": 0.1,
                        "reference_scale": 0.13,
                    },
                    {
                        "entity": "cartservice-0",
                        "modality": "trace",
                        "feature_index": 55,
                        "anomaly_score": 3.1,
                        "window_mean": 0.8,
                        "reference_median": 0.2,
                        "reference_scale": 0.19,
                    },
                ],
            }
        ],
    }


def _write_manifest(tmp_path: Path, value: dict | None = None) -> Path:
    path = tmp_path / "d1-replay.json"
    path.write_text(json.dumps(value or _manifest()), encoding="utf-8")
    return path


async def test_replay_builds_label_free_case_triggered_incident(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path)
    backend = D1ReplayBackend(
        path,
        allowed_root=tmp_path,
        expected_dataset="D1_raw_chain",
    )

    state = backend.incident_state(case_id=105, case_timestamp=1651721971)
    result = await Orchestrator(
        monitor=ThresholdMonitorAgent(),
        primary_rca=BaselineRCAAgent(),
    ).run(state)

    assert backend.case_references() == [(105, 1651721971)]
    assert result.status == "rca_completed"
    assert result.observation.service == "node-1"
    assert result.observation.labels["trigger"] == "label_free_case_boundary"
    assert result.final_rca is not None
    assert result.final_rca.selected.service == "node-1"
    assert {item.source for item in result.evidence} == {
        "d1-replay",
        "threshold-monitor",
    }
    assert "label_nodes" not in result.model_dump_json()
    assert "failure_type" not in result.model_dump_json()


def test_replay_rejects_timestamp_drift(tmp_path: Path) -> None:
    backend = D1ReplayBackend(_write_manifest(tmp_path), allowed_root=tmp_path)

    with pytest.raises(D1ReplayError, match="timestamp mismatch"):
        backend.incident_state(case_id=105, case_timestamp=1)


def test_replay_rejects_label_leakage_before_schema_validation(tmp_path: Path) -> None:
    value = _manifest()
    value["cases"][0]["label_nodes"] = ["node-1"]

    with pytest.raises(D1ReplayError, match="evaluation-only fields: label_nodes"):
        D1ReplayBackend(_write_manifest(tmp_path, value), allowed_root=tmp_path)


def test_replay_rejects_path_escape(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    path = _write_manifest(tmp_path)

    with pytest.raises(D1ReplayError, match="escapes"):
        D1ReplayBackend(path, allowed_root=allowed)


def test_replay_rejects_dataset_drift(tmp_path: Path) -> None:
    with pytest.raises(D1ReplayError, match="dataset mismatch"):
        D1ReplayBackend(
            _write_manifest(tmp_path),
            allowed_root=tmp_path,
            expected_dataset="D2",
        )
