"""Minimal API for baseline and shadow incident processing."""

from fastapi import FastAPI

from qwen_agentic_aiops.config import settings
from qwen_agentic_aiops.factory import build_orchestrator
from qwen_agentic_aiops.models.events import IncidentState, MetricObservation

app = FastAPI(
    title="QwenAgenticAIOps",
    description="Evidence-grounded multi-agent AIOps with a local Qwen decision layer",
    version="0.1.0",
)
orchestrator = build_orchestrator(settings)


@app.get("/health")
async def health() -> dict[str, str]:
    """Return service status without requiring Qwen to be available."""

    return {"status": "ok", "agent_mode": settings.agent_mode}


@app.post("/api/v1/incidents")
async def create_incident(observation: MetricObservation) -> IncidentState:
    """Process one normalized observation through the configured workflow."""

    return await orchestrator.run(IncidentState(observation=observation))
