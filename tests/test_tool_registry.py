import asyncio

from pydantic import BaseModel, ConfigDict

from qwen_agentic_aiops.agents.baseline import BaselineRCAAgent, ThresholdMonitorAgent
from qwen_agentic_aiops.core.orchestrator import Orchestrator
from qwen_agentic_aiops.models.events import (
    Evidence,
    EvidenceKind,
    IncidentState,
    MetricObservation,
)
from qwen_agentic_aiops.tools.builtin import (
    BaselineRCATool,
    MetricEvidenceTool,
    ServiceTopologyTool,
)
from qwen_agentic_aiops.tools.registry import EvidenceTool, ToolRegistry, ToolStatus


async def _incident() -> IncidentState:
    workflow = Orchestrator(
        monitor=ThresholdMonitorAgent(),
        primary_rca=BaselineRCAAgent(),
    )
    return await workflow.run(
        IncidentState(
            observation=MetricObservation(
                service="checkout-service",
                metric="cpu_usage",
                value=92,
                threshold=70,
            )
        )
    )


async def test_registry_rejects_unknown_tools_and_bad_arguments() -> None:
    state = await _incident()
    registry = ToolRegistry([MetricEvidenceTool()])

    unknown = await registry.execute("read_any_file", {"path": "/etc/passwd"}, state)
    invalid = await registry.execute(
        "get_metric_evidence",
        {"service": "checkout-service", "metric": "cpu_usage", "path": "/etc/passwd"},
        state,
    )

    assert unknown.status == ToolStatus.REJECTED
    assert invalid.status == ToolStatus.REJECTED
    assert unknown.evidence == []
    assert invalid.evidence == []


async def test_builtin_tools_return_typed_evidence() -> None:
    state = await _incident()
    registry = ToolRegistry(
        [
            MetricEvidenceTool(),
            BaselineRCATool(),
            ServiceTopologyTool({"checkout-service": ["payment-service"]}),
        ]
    )

    metric = await registry.execute(
        "get_metric_evidence",
        {"service": "checkout-service", "metric": "cpu_usage"},
        state,
    )
    baseline = await registry.execute(
        "get_baseline_rca",
        {"incident_id": state.incident_id},
        state,
    )
    topology = await registry.execute(
        "get_service_topology",
        {"service": "checkout-service"},
        state,
    )

    assert metric.status == baseline.status == topology.status == ToolStatus.SUCCESS
    assert metric.evidence[0].kind == EvidenceKind.METRIC
    assert baseline.evidence[0].kind == EvidenceKind.ALGORITHM
    assert topology.evidence[0].payload["dependencies"] == ["payment-service"]
    assert any(a.actor == "tool:get_service_topology" for a in state.audits)
    assert topology.evidence[0].evidence_id in state.evidence_ids()
    assert {spec["function"]["name"] for spec in registry.specs()} == {
        "get_baseline_rca",
        "get_metric_evidence",
        "get_service_topology",
    }


class EmptyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SlowTool(EvidenceTool):
    name = "slow_tool"
    description = "Test-only slow tool."
    input_model = EmptyInput

    async def run(self, arguments, state):
        del arguments, state
        await asyncio.sleep(0.05)
        return []


class LargeTool(EvidenceTool):
    name = "large_tool"
    description = "Test-only oversized tool."
    input_model = EmptyInput

    async def run(self, arguments, state):
        del arguments, state
        return [
            Evidence(
                kind=EvidenceKind.LOG,
                source="test",
                summary="x" * 500,
            )
        ]


async def test_registry_bounds_time_and_result_size() -> None:
    state = await _incident()
    registry = ToolRegistry(
        [SlowTool(), LargeTool()],
        timeout_seconds=0.001,
        max_result_bytes=100,
    )

    timeout = await registry.execute("slow_tool", {}, state)
    oversized = await registry.execute("large_tool", {}, state)

    assert timeout.status == ToolStatus.TIMEOUT
    assert oversized.status == ToolStatus.REJECTED
    assert oversized.evidence == []
