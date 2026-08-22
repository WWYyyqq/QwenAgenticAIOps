"""API for the configured native or LangGraph incident workflow."""

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict

from qwen_agentic_aiops.config import settings
from qwen_agentic_aiops.factory import build_workflow
from qwen_agentic_aiops.models.events import (
    DatasetCaseContext,
    IncidentState,
    MetricObservation,
)

app = FastAPI(
    title="QwenAgenticAIOps",
    description="Evidence-grounded multi-agent AIOps with a local Qwen decision layer",
    version="0.5.0",
)
workflow = build_workflow(settings)


class DatasetIncidentRequest(BaseModel):
    """A normalized observation plus a label-free algorithm case reference."""

    model_config = ConfigDict(extra="forbid")

    observation: MetricObservation
    dataset_context: DatasetCaseContext


@app.get("/health")
async def health() -> dict[str, str]:
    """Return service status without requiring Qwen to be available."""

    return {
        "status": "ok",
        "agent_mode": settings.agent_mode,
        "workflow_engine": settings.workflow_engine,
        "llm_client": settings.llm_client,
    }


@app.post("/api/v1/incidents")
async def create_incident(observation: MetricObservation) -> IncidentState:
    """Process one normalized observation through the configured workflow."""

    return await workflow.run(IncidentState(observation=observation))


@app.post("/api/v1/incidents/dataset")
async def create_dataset_incident(request: DatasetIncidentRequest) -> IncidentState:
    """Process a dataset case without accepting evaluation labels in the request."""

    return await workflow.run(
        IncidentState(
            observation=request.observation,
            dataset_context=request.dataset_context,
        )
    )
