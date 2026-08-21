from pydantic import BaseModel

from qwen_agentic_aiops.agents.baseline import BaselineRCAAgent, ThresholdMonitorAgent
from qwen_agentic_aiops.agents.qwen_shadow_rca import QwenShadowRCAAgent
from qwen_agentic_aiops.core.orchestrator import Orchestrator
from qwen_agentic_aiops.llm.client import FakeStructuredLLM, StructuredResponse
from qwen_agentic_aiops.llm.schemas import QwenRCACandidate, QwenRCADecision
from qwen_agentic_aiops.models.events import IncidentState, MetricObservation


async def _baseline_state() -> IncidentState:
    state = IncidentState(
        observation=MetricObservation(
            service="payment-service",
            metric="latency_ms",
            value=850,
            threshold=300,
        )
    )
    workflow = Orchestrator(
        monitor=ThresholdMonitorAgent(),
        primary_rca=BaselineRCAAgent(),
    )
    return await workflow.run(state)


async def test_shadow_result_is_separate_and_grounded() -> None:
    initial = await _baseline_state()
    assert initial.alert is not None
    evidence_id = initial.alert.evidence_ids[0]
    decision = QwenRCADecision(
        candidates=[
            QwenRCACandidate(
                service="payment-service",
                cause_type="latency_degradation",
                summary="The metric evidence supports a latency anomaly.",
                confidence=0.8,
                evidence_refs=[evidence_id],
            )
        ],
        selected_index=0,
        suggested_playbooks=["scale_up"],
    )
    primary_id = initial.primary_rca.result_id
    shadow = QwenShadowRCAAgent(FakeStructuredLLM(decision))

    result = await shadow.handle(initial)

    assert result.primary_rca.result_id == primary_id
    assert result.shadow_rca is not None
    assert result.shadow_rca.source == "qwen-shadow"
    assert result.shadow_rca.selected.evidence_refs == [evidence_id]
    assert any(a.prompt_version == "rca-shadow-v1" for a in result.audits)


async def test_unregistered_evidence_fails_closed() -> None:
    initial = await _baseline_state()
    primary_id = initial.primary_rca.result_id
    decision = QwenRCADecision(
        candidates=[
            QwenRCACandidate(
                service="payment-service",
                cause_type="invented",
                summary="Unsupported claim.",
                confidence=0.99,
                evidence_refs=["evidence-does-not-exist"],
            )
        ],
        selected_index=0,
    )

    result = await QwenShadowRCAAgent(FakeStructuredLLM(decision)).handle(initial)

    assert result.primary_rca.result_id == primary_id
    assert result.shadow_rca is None
    assert any("unregistered evidence" in error for error in result.errors)


class FailingLLM:
    async def structured_complete(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
        *,
        tools: list[dict[str, object]] | None = None,
    ) -> StructuredResponse:
        del messages, response_model, tools
        raise TimeoutError("model timed out")


async def test_qwen_outage_does_not_change_primary_rca() -> None:
    initial = await _baseline_state()
    primary_id = initial.primary_rca.result_id

    result = await QwenShadowRCAAgent(FailingLLM()).handle(initial)

    assert result.primary_rca.result_id == primary_id
    assert result.shadow_rca is None
    assert any("TimeoutError" in error for error in result.errors)
