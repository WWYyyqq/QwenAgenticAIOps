import json

from qwen_agentic_aiops.agents.baseline import BaselineRCAAgent, ThresholdMonitorAgent
from qwen_agentic_aiops.agents.hybrid_rca import HybridRCAAgent
from qwen_agentic_aiops.core.orchestrator import Orchestrator
from qwen_agentic_aiops.llm.client import StructuredResponse
from qwen_agentic_aiops.llm.schemas import QwenRCACandidate, QwenRCADecision
from qwen_agentic_aiops.models.events import IncidentState, MetricObservation
from qwen_agentic_aiops.tools.builtin import (
    BaselineRCATool,
    MetricEvidenceTool,
    RecentChangesTool,
    ServiceTopologyTool,
)
from qwen_agentic_aiops.tools.registry import ToolRegistry


def _tools() -> ToolRegistry:
    return ToolRegistry(
        [
            MetricEvidenceTool(),
            BaselineRCATool(),
            ServiceTopologyTool({"checkout-service": ["payment-service"]}),
            RecentChangesTool({}),
        ]
    )


def _state() -> IncidentState:
    return IncidentState(
        observation=MetricObservation(
            service="checkout-service",
            metric="cpu_usage",
            value=92,
            threshold=70,
        )
    )


class PayloadAwareLLM:
    """Build a grounded response from the exact evidence in the prompt."""

    def __init__(
        self,
        *,
        selected_service: str = "checkout-service",
        selected_cause: str = "resource_saturation",
        cite_kinds: set[str] | None = None,
        playbooks: list[str] | None = None,
    ) -> None:
        self.selected_service = selected_service
        self.selected_cause = selected_cause
        self.cite_kinds = cite_kinds or {"metric", "algorithm", "topology"}
        self.playbooks = playbooks or ["scale_up"]

    async def structured_complete(self, messages, response_model, *, tools=None):
        del tools
        payload = json.loads(messages[-1]["content"].split("\n", 1)[1])
        refs = [
            item["evidence_id"]
            for item in payload["registered_evidence"]
            if item["kind"] in self.cite_kinds
        ]
        decision = QwenRCADecision(
            candidates=[
                QwenRCACandidate(
                    service=self.selected_service,
                    cause_type=self.selected_cause,
                    summary="Evidence-fused test recommendation.",
                    confidence=0.99,
                    evidence_refs=refs,
                )
            ],
            selected_index=0,
            suggested_playbooks=self.playbooks,
        )
        return StructuredResponse(
            value=response_model.model_validate(decision.model_dump()),
            model="fake-qwen",
            latency_ms=2.0,
        )


async def test_hybrid_accepts_grounded_algorithm_agreement() -> None:
    workflow = Orchestrator(
        monitor=ThresholdMonitorAgent(),
        primary_rca=BaselineRCAAgent(),
        hybrid_rca=HybridRCAAgent(PayloadAwareLLM(), _tools()),
    )

    result = await workflow.run(_state())

    assert result.status == "rca_completed"
    assert result.primary_rca.source == "deterministic-baseline"
    assert result.hybrid_rca.source == "qwen-hybrid"
    assert result.final_rca.result_id == result.hybrid_rca.result_id
    assert result.decision_trust_score == 0.95
    assert result.decision_trust_factors["algorithm_agreement"] == 1.0


async def test_hybrid_low_trust_abstains_despite_qwen_confidence() -> None:
    llm = PayloadAwareLLM(
        selected_service="payment-service",
        selected_cause="downstream_failure",
        cite_kinds={"metric", "topology"},
    )
    workflow = Orchestrator(
        monitor=ThresholdMonitorAgent(),
        primary_rca=BaselineRCAAgent(),
        hybrid_rca=HybridRCAAgent(llm, _tools()),
    )

    result = await workflow.run(_state())

    assert result.hybrid_rca.candidates[0].score == 0.99
    assert result.decision_trust_score < 0.6
    assert result.hybrid_rca.abstain is True
    assert result.final_rca is None
    assert result.status == "needs_human_review"


async def test_hybrid_rejects_non_allowlisted_playbook() -> None:
    llm = PayloadAwareLLM(playbooks=["run_arbitrary_shell"])
    workflow = Orchestrator(
        monitor=ThresholdMonitorAgent(),
        primary_rca=BaselineRCAAgent(),
        hybrid_rca=HybridRCAAgent(llm, _tools()),
    )

    result = await workflow.run(_state())

    assert result.primary_rca is not None
    assert result.hybrid_rca is None
    assert result.final_rca is None
    assert result.status == "needs_human_review"
    assert any("non-allowlisted" in error for error in result.errors)
