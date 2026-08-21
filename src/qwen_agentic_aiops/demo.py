"""Run a deterministic local demonstration."""

import asyncio
import json

from qwen_agentic_aiops.agents.baseline import BaselineRCAAgent, ThresholdMonitorAgent
from qwen_agentic_aiops.core.orchestrator import Orchestrator
from qwen_agentic_aiops.models.events import IncidentState, MetricObservation


async def run_demo() -> IncidentState:
    """Run one CPU alert through the baseline workflow."""

    orchestrator = Orchestrator(
        monitor=ThresholdMonitorAgent(),
        primary_rca=BaselineRCAAgent(),
    )
    state = IncidentState(
        observation=MetricObservation(
            service="checkout-service",
            metric="cpu_usage",
            value=92.0,
            threshold=70.0,
        )
    )
    return await orchestrator.run(state)


def main() -> None:
    """CLI entry point."""

    state = asyncio.run(run_demo())
    print(json.dumps(state.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
