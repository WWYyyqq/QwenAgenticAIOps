import json
from pathlib import Path

import pytest

from qwen_agentic_aiops.agents.baseline import BaselineRCAAgent, ThresholdMonitorAgent
from qwen_agentic_aiops.core.orchestrator import Orchestrator
from qwen_agentic_aiops.integrations.reacr import (
    REACRArtifactBackend,
    REACRArtifactError,
    REACRTool,
    load_entity_mapping,
)
from qwen_agentic_aiops.models.events import IncidentState, MetricObservation
from qwen_agentic_aiops.tools.registry import ToolRegistry, ToolStatus


def _artifact(root: Path) -> Path:
    run_dir = root / "formal-run"
    run_dir.mkdir()
    (run_dir / "run_config.json").write_text(
        json.dumps(
            {
                "dataset": "D1_raw_chain",
                "max_train_windows": 0,
                "max_case_windows": 0,
                "train_epochs": 20,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "final_eval.json").write_text(
        json.dumps({"metrics": {"A@1": 1.0}}),
        encoding="utf-8",
    )
    (run_dir / "best_model.pt").write_bytes(b"test checkpoint")
    (run_dir / "eval_predictions.csv").write_text(
        "case_id,case_timestamp,label_nodes,Top1,Top2\n"
        "105,1651721971,node-1,node-1:8.2,cartservice-0:3.1\n",
        encoding="utf-8",
    )
    return run_dir


def test_reacr_artifact_is_label_free_and_mapped(tmp_path: Path) -> None:
    run_dir = _artifact(tmp_path)
    backend = REACRArtifactBackend(
        run_dir,
        allowed_root=tmp_path,
        entity_mapping={
            "node-1": "node-service-1",
            "cartservice-0": "cart-service-0",
        },
    )

    result = backend.predict(case_id=105, case_timestamp=1651721971, top_k=2)

    assert result.algorithm == "reacr"
    assert result.rankings[0].native_entity == "node-1"
    assert result.rankings[0].mapped_service == "node-service-1"
    assert result.provenance.artifact_scope == "formal_candidate"
    serialized = result.model_dump_json()
    assert "label_nodes" not in serialized
    assert "node-service-1" in serialized


def test_entity_mapping_is_validated_and_hashed(tmp_path: Path) -> None:
    path = tmp_path / "mapping.json"
    path.write_text('{"node-1": "node-service-1"}', encoding="utf-8")

    mapping, digest = load_entity_mapping(path)

    assert mapping == {"node-1": "node-service-1"}
    assert len(digest) == 64


def test_reacr_rejects_timestamp_mismatch_and_path_escape(tmp_path: Path) -> None:
    run_dir = _artifact(tmp_path)
    backend = REACRArtifactBackend(run_dir, allowed_root=tmp_path)

    with pytest.raises(REACRArtifactError, match="timestamp mismatch"):
        backend.predict(case_id=105, case_timestamp=1)
    with pytest.raises(REACRArtifactError, match="escapes"):
        REACRArtifactBackend(run_dir, allowed_root=tmp_path / "different-root")


async def test_reacr_tool_registers_algorithm_evidence(tmp_path: Path) -> None:
    run_dir = _artifact(tmp_path)
    backend = REACRArtifactBackend(
        run_dir,
        allowed_root=tmp_path,
        entity_mapping={
            "node-1": "node-service-1",
            "cartservice-0": "cart-service-0",
        },
    )
    workflow = Orchestrator(
        monitor=ThresholdMonitorAgent(),
        primary_rca=BaselineRCAAgent(),
    )
    state = await workflow.run(
        IncidentState(
            observation=MetricObservation(
                service="checkout-service",
                metric="cpu_usage",
                value=92,
                threshold=70,
            )
        )
    )
    registry = ToolRegistry([REACRTool(backend)])

    execution = await registry.execute(
        "run_reacr",
        {
            "dataset": "D1_raw_chain",
            "case_id": 105,
            "case_timestamp": 1651721971,
            "top_k": 2,
        },
        state,
    )

    assert execution.status == ToolStatus.SUCCESS
    assert execution.evidence[0].source == "reacr"
    assert execution.evidence[0].service == "node-service-1"
    assert execution.evidence[0].evidence_id in state.evidence_ids()


async def test_reacr_tool_rejects_unmapped_rankings(tmp_path: Path) -> None:
    run_dir = _artifact(tmp_path)
    backend = REACRArtifactBackend(run_dir, allowed_root=tmp_path)
    workflow = Orchestrator(
        monitor=ThresholdMonitorAgent(),
        primary_rca=BaselineRCAAgent(),
    )
    state = await workflow.run(
        IncidentState(
            observation=MetricObservation(
                service="checkout-service",
                metric="cpu_usage",
                value=92,
                threshold=70,
            )
        )
    )

    execution = await ToolRegistry([REACRTool(backend)]).execute(
        "run_reacr",
        {
            "dataset": "D1_raw_chain",
            "case_id": 105,
            "case_timestamp": 1651721971,
            "top_k": 2,
        },
        state,
    )

    assert execution.status == ToolStatus.FAILED
    assert "unmapped entities" in execution.error
    assert execution.evidence == []
