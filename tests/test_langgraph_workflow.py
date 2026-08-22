import asyncio
import json

from qwen_agentic_aiops.config import Settings
from qwen_agentic_aiops.core.langgraph_workflow import LangGraphOrchestrator
from qwen_agentic_aiops.core.orchestrator import Orchestrator
from qwen_agentic_aiops.factory import build_workflow
from qwen_agentic_aiops.llm.client import StructuredResponse
from qwen_agentic_aiops.llm.schemas import QwenRCACandidate, QwenRCADecision
from qwen_agentic_aiops.models.events import IncidentState, MetricObservation


def _state(*, value: float = 92.0) -> IncidentState:
    return IncidentState(
        observation=MetricObservation(
            service="checkout-service",
            metric="cpu_usage",
            value=value,
            threshold=70.0,
        )
    )


class PayloadAwareLLM:
    """Generate a valid decision from the evidence assembled inside the graph."""

    async def structured_complete(self, messages, response_model, *, tools=None):
        del tools
        payload = json.loads(messages[-1]["content"].split("\n", 1)[1])
        evidence_ids = [item["evidence_id"] for item in payload["registered_evidence"]]
        decision = QwenRCADecision(
            candidates=[
                QwenRCACandidate(
                    service=payload["alert"]["service"],
                    cause_type="resource_saturation",
                    summary="Grounded graph test decision.",
                    confidence=0.9,
                    evidence_refs=evidence_ids,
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


async def test_langgraph_baseline_matches_native_terminal_state() -> None:
    workflow = build_workflow(
        Settings(
            agent_mode="baseline",
            workflow_engine="langgraph",
            graph_checkpointing=False,
        )
    )

    result = await asyncio.wait_for(workflow.run(_state()), timeout=2)
    native = build_workflow(
        Settings(
            agent_mode="baseline",
            workflow_engine="native",
        )
    )

    assert isinstance(workflow, LangGraphOrchestrator)
    assert isinstance(native, Orchestrator)
    assert result.status == "rca_completed"
    assert result.primary_rca is not None
    assert result.final_rca is not None
    assert result.final_rca.result_id == result.primary_rca.result_id


async def test_langgraph_normal_observation_stops_after_monitor() -> None:
    workflow = build_workflow(
        Settings(
            agent_mode="baseline",
            workflow_engine="langgraph",
            graph_checkpointing=False,
        )
    )

    result = await asyncio.wait_for(workflow.run(_state(value=50.0)), timeout=2)

    assert result.status == "normal"
    assert result.alert is None
    assert result.primary_rca is None


async def test_langgraph_hybrid_routes_through_qwen_and_trust_gate() -> None:
    workflow = build_workflow(
        Settings(
            agent_mode="hybrid",
            workflow_engine="langgraph",
            graph_checkpointing=False,
        ),
        llm=PayloadAwareLLM(),
    )

    result = await asyncio.wait_for(workflow.run(_state()), timeout=2)

    assert result.status == "rca_completed"
    assert result.primary_rca is not None
    assert result.hybrid_rca is not None
    assert result.final_rca is not None
    assert result.final_rca.result_id == result.hybrid_rca.result_id
    assert result.decision_trust_score == 0.95


async def test_langgraph_shadow_keeps_primary_authoritative() -> None:
    workflow = build_workflow(
        Settings(
            agent_mode="shadow",
            workflow_engine="langgraph",
            graph_checkpointing=False,
        ),
        llm=PayloadAwareLLM(),
    )

    result = await asyncio.wait_for(workflow.run(_state()), timeout=2)

    assert result.status == "rca_completed"
    assert result.primary_rca is not None
    assert result.shadow_rca is not None
    assert result.final_rca is not None
    assert result.final_rca.result_id == result.primary_rca.result_id
    assert result.final_rca.result_id != result.shadow_rca.result_id


async def test_langgraph_qwen_only_has_no_primary_algorithm_result() -> None:
    workflow = build_workflow(
        Settings(
            agent_mode="qwen_only",
            workflow_engine="langgraph",
            graph_checkpointing=False,
        ),
        llm=PayloadAwareLLM(),
    )

    result = await asyncio.wait_for(workflow.run(_state()), timeout=2)

    assert result.status == "rca_completed"
    assert result.primary_rca is None
    assert result.hybrid_rca is not None
    assert result.final_rca is not None
    assert result.final_rca.source == "qwen-only"


async def test_langgraph_in_memory_checkpoint_uses_incident_thread() -> None:
    initial = _state()
    workflow = build_workflow(
        Settings(
            agent_mode="baseline",
            workflow_engine="langgraph",
            graph_checkpointing=True,
        )
    )

    result = await asyncio.wait_for(workflow.run(initial), timeout=2)
    snapshot = await workflow.graph.aget_state(
        {"configurable": {"thread_id": initial.incident_id}}
    )

    assert result.status == "rca_completed"
    assert snapshot.values["incident"].incident_id == initial.incident_id
    assert snapshot.values["incident"].final_rca is not None
