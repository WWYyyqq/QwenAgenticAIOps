import json

from qwen_agentic_aiops.agents.baseline import BaselineRCAAgent, ThresholdMonitorAgent
from qwen_agentic_aiops.agents.qwen_only_rca import QwenOnlyRCAAgent
from qwen_agentic_aiops.core.orchestrator import Orchestrator
from qwen_agentic_aiops.llm.client import StructuredResponse
from qwen_agentic_aiops.llm.schemas import QwenRCACandidate, QwenRCADecision
from qwen_agentic_aiops.models.events import (
    Evidence,
    EvidenceKind,
    IncidentState,
    MetricObservation,
)
from qwen_agentic_aiops.tools.builtin import MetricEvidenceTool
from qwen_agentic_aiops.tools.registry import ToolRegistry


class TelemetryOnlyLLM:
    def __init__(self) -> None:
        self.payload: dict | None = None

    async def structured_complete(self, messages, response_model, *, tools=None):
        del tools
        self.payload = json.loads(messages[-1]["content"].split("\n", 1)[1])
        evidence_id = self.payload["registered_evidence"][0]["evidence_id"]
        value = QwenRCADecision(
            candidates=[
                QwenRCACandidate(
                    service="service-a",
                    cause_type="telemetry_anomaly",
                    summary="Telemetry-only root-cause hypothesis.",
                    confidence=0.7,
                    evidence_refs=[evidence_id],
                )
            ],
            selected_index=0,
        )
        return StructuredResponse(
            value=response_model.model_validate(value.model_dump()),
            model="fake-qwen",
            latency_ms=1.0,
        )


async def test_qwen_only_never_receives_baseline_or_reacr() -> None:
    llm = TelemetryOnlyLLM()
    state = IncidentState(
        observation=MetricObservation(
            service="service-a",
            metric="case_trigger",
            value=1,
            threshold=0.5,
        ),
        evidence=[
            Evidence(
                kind=EvidenceKind.METRIC,
                source="d1-replay",
                service="service-a",
                summary="Telemetry window.",
                payload={"anomalies": [{"entity": "service-a"}]},
            )
        ],
    )
    result = await Orchestrator(
        monitor=ThresholdMonitorAgent(),
        primary_rca=BaselineRCAAgent(),
        hybrid_rca=QwenOnlyRCAAgent(llm, ToolRegistry([MetricEvidenceTool()])),
    ).run(state)

    assert result.status == "rca_completed"
    assert result.final_rca is not None
    assert result.final_rca.source == "qwen-only"
    assert "primary_rca" not in llm.payload
    assert all(item["source"] != "reacr" for item in llm.payload["registered_evidence"])
    assert llm.payload["ablation_contract"]["algorithm_inputs"] == []


def test_qwen_only_rejects_algorithm_tools() -> None:
    class FakeAlgorithmTool(MetricEvidenceTool):
        name = "run_reacr"

    try:
        QwenOnlyRCAAgent(TelemetryOnlyLLM(), ToolRegistry([FakeAlgorithmTool()]))
    except ValueError as exc:
        assert "cannot include" in str(exc)
    else:
        raise AssertionError("Qwen-only accepted an algorithm tool")
