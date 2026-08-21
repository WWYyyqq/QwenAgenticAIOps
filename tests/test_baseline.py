from qwen_agentic_aiops.agents.baseline import BaselineRCAAgent, ThresholdMonitorAgent
from qwen_agentic_aiops.core.orchestrator import Orchestrator
from qwen_agentic_aiops.models.events import IncidentState, MetricObservation


async def test_normal_observation_stops_before_rca() -> None:
    workflow = Orchestrator(
        monitor=ThresholdMonitorAgent(),
        primary_rca=BaselineRCAAgent(),
    )
    state = IncidentState(
        observation=MetricObservation(
            service="checkout-service",
            metric="cpu_usage",
            value=50,
            threshold=70,
        )
    )

    result = await workflow.run(state)

    assert result.status == "normal"
    assert result.alert is None
    assert result.primary_rca is None


async def test_alert_produces_deterministic_primary_rca() -> None:
    workflow = Orchestrator(
        monitor=ThresholdMonitorAgent(),
        primary_rca=BaselineRCAAgent(),
    )
    state = IncidentState(
        observation=MetricObservation(
            service="checkout-service",
            metric="cpu_usage",
            value=92,
            threshold=70,
        )
    )

    result = await workflow.run(state)

    assert result.status == "rca_completed"
    assert result.alert is not None
    assert result.primary_rca is not None
    assert result.primary_rca.selected.service == "checkout-service"
    assert result.primary_rca.selected.cause_type == "resource_saturation"
    assert result.final_rca.result_id == result.primary_rca.result_id
    assert result.shadow_rca is None
