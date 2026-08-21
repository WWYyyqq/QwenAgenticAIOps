import json
from pathlib import Path

from qwen_agentic_aiops.agents.baseline import BaselineRCAAgent, ThresholdMonitorAgent
from qwen_agentic_aiops.agents.hybrid_rca import HybridRCAAgent
from qwen_agentic_aiops.core.orchestrator import Orchestrator
from qwen_agentic_aiops.integrations.reacr import REACRArtifactBackend, REACRTool
from qwen_agentic_aiops.llm.client import StructuredResponse
from qwen_agentic_aiops.llm.schemas import QwenRCACandidate, QwenRCADecision
from qwen_agentic_aiops.models.events import (
    DatasetCaseContext,
    IncidentState,
    MetricObservation,
)
from qwen_agentic_aiops.tools.builtin import BaselineRCATool, MetricEvidenceTool
from qwen_agentic_aiops.tools.registry import ToolRegistry


def _artifact(root: Path) -> Path:
    run_dir = root / "run"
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
    (run_dir / "final_eval.json").write_text("{}", encoding="utf-8")
    (run_dir / "best_model.pt").write_bytes(b"checkpoint")
    (run_dir / "eval_predictions.csv").write_text(
        "case_id,case_timestamp,label_nodes,Top1,Top2\n"
        "105,1651721971,node-1,node-1:8.2,cartservice-0:3.1\n",
        encoding="utf-8",
    )
    return run_dir


class EvidenceSelectingLLM:
    """Select either REACR Top1 or the baseline using only prompt evidence."""

    def __init__(self, *, prefer_reacr: bool, cite_reacr: bool = True) -> None:
        self.prefer_reacr = prefer_reacr
        self.cite_reacr = cite_reacr
        self.last_payload: dict | None = None

    async def structured_complete(self, messages, response_model, *, tools=None):
        del tools
        payload = json.loads(messages[-1]["content"].split("\n", 1)[1])
        self.last_payload = payload
        assert "label_nodes" not in messages[-1]["content"]

        reacr = next(
            (
                item
                for item in payload["registered_evidence"]
                if item["source"] == "reacr"
            ),
            None,
        )
        if self.prefer_reacr and reacr:
            service = reacr["payload"]["rankings"][0]["mapped_service"]
            cause = "reacr_ranked_root"
        else:
            selected = payload["primary_rca"]["candidates"][0]
            service = selected["service"]
            cause = selected["cause_type"]

        decision = QwenRCADecision(
            candidates=[
                QwenRCACandidate(
                    service=service,
                    cause_type=cause,
                    summary="Grounded algorithm evidence fusion.",
                    confidence=0.99,
                    evidence_refs=[
                        item["evidence_id"]
                        for item in payload["registered_evidence"]
                        if self.cite_reacr or item["source"] != "reacr"
                    ],
                )
            ],
            selected_index=0,
            suggested_playbooks=["scale_up"],
        )
        return StructuredResponse(
            value=response_model.model_validate(decision.model_dump()),
            model="fake-qwen",
            latency_ms=1.0,
        )


def _state(*, timestamp: int = 1651721971) -> IncidentState:
    return IncidentState(
        observation=MetricObservation(
            service="checkout-service",
            metric="cpu_usage",
            value=92,
            threshold=70,
        ),
        dataset_context=DatasetCaseContext(
            dataset="D1_raw_chain",
            case_id=105,
            case_timestamp=timestamp,
        ),
    )


def _workflow(tmp_path: Path, llm: EvidenceSelectingLLM) -> Orchestrator:
    backend = REACRArtifactBackend(
        _artifact(tmp_path),
        allowed_root=tmp_path,
        entity_mapping={"node-1": "node-1", "cartservice-0": "cartservice-0"},
    )
    tools = ToolRegistry([MetricEvidenceTool(), BaselineRCATool(), REACRTool(backend)])
    return Orchestrator(
        monitor=ThresholdMonitorAgent(),
        primary_rca=BaselineRCAAgent(),
        hybrid_rca=HybridRCAAgent(llm, tools),
    )


async def test_reacr_evidence_drives_grounded_hybrid_decision(tmp_path: Path) -> None:
    llm = EvidenceSelectingLLM(prefer_reacr=True)

    result = await _workflow(tmp_path, llm).run(_state())

    assert result.status == "rca_completed"
    assert result.final_rca.selected.service == "node-1"
    assert result.decision_trust_score == 0.8
    assert any(item.source == "reacr" for item in result.evidence)
    assert any(a.actor == "tool:run_reacr" and a.status == "success" for a in result.audits)
    assert llm.last_payload["dataset_context"]["case_id"] == 105


async def test_reacr_timestamp_failure_falls_back_without_labels(tmp_path: Path) -> None:
    llm = EvidenceSelectingLLM(prefer_reacr=True)

    result = await _workflow(tmp_path, llm).run(_state(timestamp=1))

    assert result.status == "rca_completed"
    assert result.final_rca.selected.service == "checkout-service"
    assert not any(item.source == "reacr" for item in result.evidence)
    assert any(a.actor == "tool:run_reacr" and a.status == "failed" for a in result.audits)
    assert "label_nodes" not in json.dumps(llm.last_payload)


async def test_hybrid_rejects_decision_that_ignores_successful_reacr(tmp_path: Path) -> None:
    llm = EvidenceSelectingLLM(prefer_reacr=False, cite_reacr=False)

    result = await _workflow(tmp_path, llm).run(_state())

    assert result.primary_rca is not None
    assert result.hybrid_rca is None
    assert result.final_rca is None
    assert result.status == "needs_human_review"
    assert any("required algorithm evidence" in error for error in result.errors)
